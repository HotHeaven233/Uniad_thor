"""GPU worker. Reuse the repository's selective Encoder instrumentation inside UniAD."""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from design import PAIR_SEED, SCENES, encode_mask, frame_pairs, load_run, query_counts, query_ids

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'tools/test/encoder_cost'))
import profile_encoder_model_a_thor as base


def git_head():
    p = subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'], capture_output=True,text=True)
    return p.stdout.strip() or 'unavailable'


def forward(model, ds, idx, scene, data_seed, state):
    base.seed_everything(data_seed)
    data = base.collate([ds[idx]], samples_per_gpu=1)
    meta = base._get_first_meta(data)
    if str(meta.get('scene_token', '')) != scene:
        raise RuntimeError(f'Wrong scene at dataset index {idx}')
    state['record'] = None
    base.torch.cuda.synchronize()
    start = time.perf_counter()
    with base.torch.no_grad():
        result = model(return_loss=False, rescale=True, **data)
    base.torch.cuda.synchronize()
    elapsed = (time.perf_counter()-start)*1000
    del result
    if state['record'] is None:
        raise RuntimeError('Encoder was not reached through the full model forward')
    return elapsed, str(meta.get('sample_idx', idx))


def collect(out, seed):
    torch = base.torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for data collection')
    cfg_path = Path(os.environ.get('CONFIG','projects/configs/stage2_e2e/base_e2e_tf32.py')).resolve()
    weight = Path(os.environ.get('CHECKPOINT','ckpts/uniad_base_e2e.pth')).resolve()
    for p in (cfg_path,weight):
        if not p.is_file():
            raise FileNotFoundError(p)
    ae, warp = base.load_ae(HERE/'ae')
    base.seed_everything(PAIR_SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    cfg = base.Config.fromfile(str(cfg_path))
    if cfg.get('fp16') is not None:
        raise ValueError('Expected FP32 tensors with TF32 allowed')
    base.import_project_modules(cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    if int(cfg.data.test.pop('samples_per_gpu',1)) != 1:
        raise ValueError('Expected sample batch size 1')
    ds = base.build_dataset(cfg.data.test)
    pairs, counts = frame_pairs(ds.data_infos), query_counts(seed)
    manifest = dict(version=2,seed=seed,counts=counts,pairs=pairs,frame_seed=PAIR_SEED,
                    config=str(cfg_path),checkpoint=str(weight),git=git_head(),
                    ae_blobs=base.EXPECTED,grid=[200,200],torch=str(torch.__version__),
                    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),tf32_allowed=True,
                    cudnn_benchmark=False,mask_storage='little-endian packbits; row-major 200x200',
                    metric='CUDA events inside encoder.forward, excluding head-side warp')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    model = base.build_model(cfg.model,test_cfg=cfg.get('test_cfg'))
    ckpt = base.load_checkpoint(model,str(weight),map_location='cpu')
    model.CLASSES = ckpt.get('meta',{}).get('CLASSES',ds.CLASSES)
    del ckpt
    model.eval().cuda()
    state = base.install(model,ae,warp)
    net = base.MMDataParallel(model,device_ids=[torch.cuda.current_device()])
    # Prime both the dense and selective code paths once before measured pairs.
    first = pairs[0]
    base._reset_temporal_state(model)
    forward(net,ds,first['previous'],first['scene'],PAIR_SEED,state)
    state.update(mode='measure',indices=query_ids(seed,0,20000))
    forward(net,ds,first['measured'],first['scene'],PAIR_SEED+1,state)
    num = 0
    with (out/'frames.csv').open('x',newline='') as f, (out/'masks.bin').open('xb') as masks:
        writer = None
        for pi, pair in enumerate(pairs):
            order = list(counts)
            random.Random(f'order/{seed}/{pi}').shuffle(order)
            for q in order:
                base._reset_temporal_state(model)
                state.update(mode='warm',cache=None,pose=None,indices=None,warped=None,warped_layers=None)
                forward(net,ds,pair['previous'],pair['scene'],PAIR_SEED+pi*2,state)
                ids = query_ids(seed,pi,q)
                bits = encode_mask(ids)
                state.update(mode='measure',indices=ids)
                e2e, token = forward(net,ds,pair['measured'],pair['scene'],PAIR_SEED+pi*2+1,state)
                rec = state['record']
                if rec['n'] != q:
                    raise RuntimeError('Actual count does not match requested count')
                visibility = state['mask'].any(-1)[:,:,ids.tolist()].sum(-1).reshape(-1).cpu().tolist()
                row = dict(seed=seed,pair_id=pi,scene=pair['scene'],sample=token,
                           previous=pair['previous'],measured=pair['measured'],requested_queries=q,
                           actual_queries=rec['n'],encoder_core_ms=base.ms(rec['core']),
                           encoder_wrapper_ms=base.ms(rec['total']),warp_ms=base.ms(rec['warp']),
                           encoder_wrapper_host_ms=rec['host'],e2e_wall_ms=e2e,
                           tsa_counts=json.dumps(state['tsa']),sca_counts=json.dumps(state['sca']),
                           ffn_counts=json.dumps(state['ffn']),visible_per_camera=json.dumps(visibility),
                           mask_offset=masks.tell(),mask_sha256=hashlib.sha256(bits).hexdigest())
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row))
                    writer.writeheader()
                masks.write(bits)
                writer.writerow(row)
                masks.flush()
                f.flush()
                num += 1
                print(f"[{num}/{SCENES*len(counts)}] seed={seed} q={q} core={row['encoder_core_ms']:.2f} ms",flush=True)
    load_run(out,seed,check_marker=False)
    (out/'COMPLETE').write_text('ok\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    collect(args.out.resolve(),args.seed)
