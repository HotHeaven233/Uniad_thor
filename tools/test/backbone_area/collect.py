"""Measure random camera crops inside the actual UniAD evaluation forward."""
import argparse
import csv
import importlib
import json
import random
import secrets
import sys
import time
from pathlib import Path

from area_design import sample_shapes

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/test/figure3_thor'))
# Reuse the repository's model initialization, temporal reset and scene utilities.
from profile_figure3_thor import (Config, MMDataParallel, build_dataset, build_model,
                                  check_manifest, collate, command, load_checkpoint,
                                  make_manifest, reset, seed, torch)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def image_size(batch):
    value = batch["img"]
    while not torch.is_tensor(value):
        if isinstance(value, (tuple, list)):
            if len(value) != 1:
                raise ValueError("Expected one device and one test augmentation")
            value = value[0]
        else:
            value = value.data
    if value.ndim != 5 or tuple(value.shape[:2]) != (1, 6):
        raise ValueError(f"Expected one frame and six cameras, got {value.shape}")
    return tuple(value.shape[-2:])


class AreaProbe:
    """One contiguous B=1 input per camera, same target size across a frame."""
    strides = (8, 16, 32, 64)

    def __init__(self, model, image_hw):
        self.model = model
        self.image_hw = image_hw
        self.calls = 0
        self.shape = None
        self.box = None
        self.events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)]
                       for _ in range(6)]

    def extract(self, img, len_queue=None):
        if (len_queue is not None or tuple(img.shape[:2]) != (1, 6)
                or tuple(img.shape[-2:]) != self.image_hw or img.dtype != torch.float32):
            raise RuntimeError(f"Unexpected test input {img.shape}, {img.dtype}")
        self.calls += 1
        h, w = self.shape
        H, W = self.image_hw
        # Position is held fixed by rule. Align origin to the coarsest FPN grid.
        y, x = (H - h) // 128 * 64, (W - w) // 128 * 64
        self.box = (y, x)
        flat = img[0]
        if self.model.use_grid_mask:
            flat = self.model.grid_mask(flat)
        canvas = []
        for cam, (start, resnet_end, fpn_end) in enumerate(self.events):
            crop = flat[cam:cam + 1, :, y:y + h, x:x + w].contiguous()
            start.record()
            feats = self.model.img_backbone(crop)
            resnet_end.record()
            if isinstance(feats, dict):
                feats = list(feats.values())
            levels = self.model.img_neck(feats)
            fpn_end.record()
            if len(levels) != len(self.strides):
                raise RuntimeError("Expected four FPN levels")
            for level, (feat, stride) in enumerate(zip(levels, self.strides)):
                hh, ww = feat.shape[-2:]
                if (hh, ww) != ((h + stride - 1) // stride, (w + stride - 1) // stride):
                    raise RuntimeError(f"Unexpected FPN output {feat.shape}, stride {stride}")
                if cam == 0:
                    canvas.append(feat.new_zeros((1, 6, feat.shape[1],
                                                  (H + stride - 1) // stride,
                                                  (W + stride - 1) // stride)))
                yy, xx = y // stride, x // stride
                canvas[level][:, cam, :, yy:yy + hh, xx:xx + ww] = feat
        return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('checkpoint')
    p.add_argument('--out', type=Path, required=True)
    for name, default in [('shapes', 100), ('scenes', 3), ('warmup', 2),
                          ('repeats', 2), ('frames-per-scene', 1)]:
        p.add_argument('--' + name, type=int, default=default)
    p.add_argument('--seed', type=int, help='Reproduce scene selection, shapes and ordering')
    a = p.parse_args()
    if a.seed is None:
        a.seed = secrets.randbits(32)
    if not 0 <= a.seed < 2**32:
        p.error('Seed must be a 32-bit unsigned integer')
    print(f'Experiment seed: {a.seed}', flush=True)
    if min(a.scenes, a.repeats, a.frames_per_scene, a.warmup) < 1:
        p.error("Scenes, repeats, frames and warmup must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Thor CUDA device required")
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {a.out}")
    seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = Config.fromfile(a.config)
    torch.backends.cudnn.benchmark = False  # many distinct shapes
    if cfg.get('fp16') is not None:
        raise ValueError("This experiment expects FP32 tensors with TF32 allowed")
    if cfg.get('custom_imports'):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg.custom_imports)
    if cfg.get('plugin') and cfg.get('plugin_dir'):
        importlib.import_module(cfg.plugin_dir.rstrip('/').replace('/', '.'))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    if int(cfg.data.test.pop('samples_per_gpu', 1)) != 1:
        raise ValueError("Expected samples_per_gpu=1")
    ds = build_dataset(cfg.data.test)
    cases = make_manifest(ds, a)
    check_manifest(ds, cases)
    if any(len(c["measure"]) != a.frames_per_scene for c in cases["cases"]):
        raise RuntimeError("Selected scene too short for requested frame count")
    def batch(idx):
        seed((a.seed + idx) % 2**32)
        return collate([ds[idx]], samples_per_gpu=1)
    size = image_size(batch(cases['cases'][0]['warmup'][0]))
    shapes = sample_shapes(*size, a.shapes, a.seed)
    save(a.out/'manifest.json', dict(image_hw=size, shapes=shapes, **cases))
    save(a.out/'environment.json', dict(args={**vars(a), 'out': str(a.out)},
         git=command(['git','rev-parse','HEAD']), gpu=torch.cuda.get_device_name(),
         torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
         tf32_allowed=True, cudnn_benchmark=False, power=command(['nvpmodel','-q']),
         clocks=command(['jetson_clocks','--show'])))
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    ckpt = load_checkpoint(model, a.checkpoint, map_location='cpu')
    model.CLASSES = ckpt.get('meta', {}).get('CLASSES', ds.CLASSES)
    del ckpt
    model.eval().cuda()
    probe = AreaProbe(model, size)
    model.extract_img_feat = probe.extract
    net = MMDataParallel(model, device_ids=[torch.cuda.current_device()])
    fields = ('scene','frame','repeat','camera','h','w','pixels','area_pct',
              'crop_y','crop_x','resnet_ms','fpn_ms','resnet_fpn_ms','e2e_wall_ms')
    count = 0
    with (a.out/'raw.csv').open('x', newline='') as handle, torch.no_grad():
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        order = random.Random(f'order:{a.seed}')
        for rep in range(a.repeats):
            for case in cases['cases']:
                sequence = list(shapes)
                order.shuffle(sequence)
                for shape in sequence:
                    h, w = shape['h'], shape['w']
                    probe.shape = (h, w)
                    reset(model)
                    for idx in case['warmup'] + case['measure']:
                        data = batch(idx)
                        probe.calls = 0
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        result = net(return_loss=False, rescale=True, **data)
                        torch.cuda.synchronize()
                        wall = (time.perf_counter() - t0) * 1000
                        del result
                        if probe.calls != 1:
                            raise RuntimeError(f"Expected one extract_img_feat call, got {probe.calls}")
                        if idx not in case['measure']:
                            continue
                        for cam, (start, mid, end) in enumerate(probe.events):
                            writer.writerow(dict(scene=case['scene'],frame=idx,repeat=rep,
                                **shape,camera=cam,pixels=h*w,area_pct=100*h*w/(size[0]*size[1]),
                                crop_y=probe.box[0],crop_x=probe.box[1],resnet_ms=start.elapsed_time(mid),
                                fpn_ms=mid.elapsed_time(end),resnet_fpn_ms=start.elapsed_time(end),
                                e2e_wall_ms=wall))
                        count += 1
                        handle.flush()
                        print(f"[{count}] frame={idx} rep={rep} crop={h}x{w} E2E={wall:.1f} ms", flush=True)
    expected = a.shapes*a.scenes*a.frames_per_scene*a.repeats
    if count != expected:
        raise RuntimeError(f"Expected {expected} frames, got {count}")
    save(a.out/'complete.json', dict(measured_frames=count,camera_rows=6*count))


if __name__ == '__main__':
    main()
