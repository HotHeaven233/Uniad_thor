import argparse
import csv
import hashlib
import json
import os
import random
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

root = Path.cwd()
loc = root/"tools/test/encoder_locality"
sys.path[:0] = [str(loc), str(root/"tools/test/encoder_cost")]
import workload as w
from four_ops import make_methods
from four_cuda import build

base = w.base


def setup(seed):
    cfgpath = Path(os.getenv("CONFIG", "projects/configs/stage2_e2e/base_e2e_tf32.py")).resolve()
    weight = Path(os.getenv("CHECKPOINT", "ckpts/uniad_base_e2e.pth")).resolve()
    base.seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    cfg = base.Config.fromfile(str(cfgpath))
    base.import_project_modules(cfg)
    cfg.model.pretrained = cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    if cfg.get("fp16") is not None or int(cfg.data.test.pop("samples_per_gpu", 1)) != 1:
        raise ValueError("Expected batch-one FP32")
    ds = base.build_dataset(cfg.data.test)
    model = base.build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    ck = base.load_checkpoint(model, str(weight), map_location="cpu")
    model.CLASSES = ck.get("meta", {}).get("CLASSES", ds.CLASSES)
    del ck
    model.eval().cuda()
    ae, warp = base.load_ae(loc/"ae")
    state = base.install(model, ae, warp)
    net = base.MMDataParallel(model, device_ids=[torch.cuda.current_device()])
    return ds, model, state, net, str(cfgpath), str(weight)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main(a):
    masks = []
    for path in a.mask:
        ids = np.load(path, allow_pickle=False)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < ids.size < 40000
                or ids.min() < 0 or ids.max() >= 40000 or len(np.unique(ids)) != len(ids)):
            raise ValueError(f"Invalid real mask: {path}")
        masks.append((path.resolve(), np.sort(ids.astype(np.int64))))

    a.out.mkdir(parents=True, exist_ok=False)
    ds, model, st, net, cfg, ckpt = setup(a.seed)
    enc = model.pts_bbox_head.transformer.encoder
    scas = [layer.attentions[1] for layer in enc.layers]
    cache = []
    fused = build(root/"work_dirs/Thor_SCA_Four_build/mmcv_source")
    methods = make_methods(scas, fused, cache)
    manifest = dict(seed=a.seed, repeats=a.repeats, config=cfg, checkpoint=ckpt,
                    torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                    cuda=torch.version.cuda, git=w.git_head(), tf32=False,
                    strict_bits=a.strict_bits,
                    reference="profile_encoder_model_a_thor.install / AE forward_selective",
                    masks=[str(p) for p,_ in masks])
    (a.out/"run.json").write_text(json.dumps(manifest, indent=2))
    summary = []

    for case, (path, ids) in enumerate(masks):
        token = path.stem
        cur, = [i for i,d in enumerate(ds.data_infos) if str(d["token"]) == token]
        info = ds.data_infos[cur]
        scene = str(info["scene_token"])
        older = [i for i,d in enumerate(ds.data_infos)
                 if str(d["scene_token"]) == scene and d["timestamp"] < info["timestamp"]]
        if not older:
            raise ValueError(f"Missing preceding frame for {token}")
        prev = max(older, key=lambda i: ds.data_infos[i]["timestamp"])
        dest = a.out/f"{case:02d}_Q{len(ids)}_{token}"
        dest.mkdir()
        (dest/"input.json").write_text(json.dumps(dict(
            mask=str(path), scene=scene, previous=str(ds.data_infos[prev]["token"]),
            token=token, q=len(ids), ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest()
        ), indent=2))

        def run(arm, check=False):
            base._reset_temporal_state(model)
            st.update(mode="warm", indices=None, cache=None, pose=None,
                      warped=None, warped_layers=None)
            _, warm_token = w.forward(net, ds, prev, scene, w.PAIR_SEED+prev, st)
            if warm_token != str(ds.data_infos[prev]["token"]):
                raise RuntimeError("Incorrect preceding frame")

            st.update(mode="measure", indices=ids)
            cache.clear()
            observed, geometry = {}, []

            def save(name):
                def hook(mod, args, out):
                    observed[name] = out.detach().cpu().clone()
                return hook

            def check_geometry(mod, args, kw):
                pair = (kw["reference_points_cam"], kw["bev_mask"])
                if not geometry:
                    geometry.extend(x.detach().clone() for x in pair)
                elif not all(torch.equal(x,y) for x,y in zip(geometry,pair)):
                    raise ValueError("SCA geometry differs across layers")

            with ExitStack() as stack:
                for mod, method in methods[arm]:
                    stack.enter_context(patch.object(mod, "forward", method))
                if check:
                    for k, sca in enumerate(scas):
                        stack.callback(sca.register_forward_hook(save(f"sca{k}")).remove)
                        handle = sca.register_forward_pre_hook(check_geometry, with_kwargs=True)
                        stack.callback(handle.remove)
                    stack.callback(enc.register_forward_hook(save("encoder")).remove)
                wall, got = w.forward(net, ds, cur, scene, w.PAIR_SEED+cur, st)

            r = st["record"]
            if got != token or r["n"] != len(ids) or r["layer_count"] != len(scas):
                raise RuntimeError("Wrong frame, query count or layer count")
            if check:
                if len(observed) != len(scas)+1 or len(st["cache"]) != len(scas):
                    raise RuntimeError("Incomplete forward validation")
                observed.update({f"cache{k}":x.detach().cpu().clone()
                                 for k,x in enumerate(st["cache"])})
                return observed
            return dict(wrapper_ms=base.ms(r["total"]), core_ms=base.ms(r["core"]),
                        warp_ms=base.ms(r["warp"]), e2e_ms=wall)

        print(f"Checking {token} Q={len(ids)}", flush=True)
        ref = run("A", True)
        checks = []
        for arm in "BCD":
            got = run(arm, True)
            for name, x in ref.items():
                y = got[name]
                if x.shape != y.shape or x.dtype != torch.float32 or y.dtype != x.dtype:
                    raise ValueError(f"{arm}/{name}: shape or dtype changed")
                bitwise = torch.equal(x.contiguous().view(torch.int32),
                                      y.contiguous().view(torch.int32))
                bad = int((~torch.isclose(y, x, rtol=1e-3, atol=1e-4)).sum())
                checks.append(dict(arm=arm, tensor=name, max_abs=float((x-y).abs().max()),
                                   outside_tol=bad, bitwise=bitwise))
                if bad or (a.strict_bits and not bitwise):
                    write_csv(dest/"validation.csv", checks)
                    raise ValueError(f"Validation failed: {checks[-1]}")
            del got
            print(f"PASS {arm} Q={len(ids)}", flush=True)
        del ref
        write_csv(dest/"validation.csv", checks)

        # Uninstrumented warm-up, followed by balanced paired timing.
        for arm in "ABCD":
            run(arm)
        order = list("ABCD")
        random.Random(f"{a.seed}/{token}/{len(ids)}").shuffle(order)
        square = ((0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1))
        rows, rounds = [], []
        for rep in range(a.repeats):
            times = {}
            for pos, i in enumerate(square[rep%4]):
                arm = order[i]
                times[arm] = run(arm)
                rows.append(dict(repeat=rep+1, position=pos+1, arm=arm, **times[arm]))
            rounds.append(times)
            write_csv(dest/"timings.partial.csv", rows)
            print(f"Q={len(ids)} paired {rep+1}/{a.repeats}", flush=True)
        (dest/"timings.partial.csv").rename(dest/"timings.csv")

        for arm in "BCD":
            for metric in rounds[0]["A"]:
                delta = [r["A"][metric]-r[arm][metric] for r in rounds]
                result = dict(case=case, token=token, q=len(ids), arm=arm, metric=metric,
                              A_ms=median(r["A"][metric] for r in rounds),
                              arm_ms=median(r[arm][metric] for r in rounds),
                              gain_ms=median(delta), faster=sum(d>0 for d in delta),
                              repeats=a.repeats)
                summary.append(result)
                if metric == "wrapper_ms":
                    print(f"Q={len(ids)} A->{arm} wrapper {median(delta):+.3f} ms, "
                          f"faster={result['faster']}/{a.repeats}", flush=True)
        write_csv(a.out/"summary.csv", summary)
    (a.out/"COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mask", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--strict-bits", action="store_true")
    a = p.parse_args()
    if a.repeats < 1 or not 0 <= a.seed < 2**32:
        p.error("Invalid repeats or seed")
    main(a)
