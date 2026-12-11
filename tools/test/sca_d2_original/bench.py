import argparse
import hashlib
import inspect
import json
import random
import sys
import textwrap
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.cpp_extension import load_inline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sca_four_original"))
from run_four import base, setup, w, write_csv

TOKEN = "61f89208546a4045af336659ebe8db05"
BUDGETS = [
    (196, 1984,  "20261210_023425_f120_0AYx"),
    (450, 5802,  "20261210_021630_f12_LGGe"),
    (700, 14492, "20261210_020817_f12_q9ln"),
]


def extension(m, enc):
    h, l, p, z = map(int, (
        m.num_heads, m.num_levels, m.num_points, enc.num_points_in_pillar))
    if min(h, l, p, z) < 1 or p % z:
        raise ValueError(f"Unexpected dimensions: {h,l,p,z}")
    defines = (f"#define THOR_D2_NH {h}\n#define THOR_D2_NL {l}\n"
               f"#define THOR_D2_NP {p}\n#define THOR_D2_NZ {z}\n")
    src = defines + (HERE / "coord.cu").read_text()
    key = hashlib.sha256(src.encode()).hexdigest()[:12]
    return load_inline(
        name="thor_d2_" + key,
        cpp_sources="torch::Tensor coords(torch::Tensor,torch::Tensor,torch::Tensor);",
        cuda_sources=src,
        functions=["coords"],
        extra_cuda_cflags=["-O3", "--ftz=false", "--prec-div=true"],
    ).coords


def instrument(m, arm, mode, fused, save, stamps):
    if arm == "A" and mode == "main":
        return None

    native = inspect.unwrap(type(m).forward)
    src = textwrap.dedent(inspect.getsource(native))
    start = src.index("    if reference_points.shape[-1] == 2:")
    dispatch = src.index("    if torch.cuda.is_available() and value.is_cuda:", start)
    end = src.index("    if not self.batch_first:", dispatch)
    sampler = src[dispatch:end]
    if sampler.count("MultiScaleDeformableAttnFunction.apply(") != 1:
        raise RuntimeError("Unexpected native MMCV sampler dispatch")

    if arm == "A":
        coord = src[start:dispatch]
    else:
        coord = "    sampling_locations = fused(reference_points, sampling_offsets, spatial_shapes)\n"

    before = after = done = ""
    if mode == "diag":
        before, after, done = [f"    stamps[{i}].record()\n" for i in range(3)]
    elif mode == "check":
        after = "    save(sampling_locations)\n"

    # Preserve native projections, softmax, sampler call and output layout.
    body = src[:start] + before + coord + after + sampler + done + src[end:]
    ns = dict(native.__globals__, fused=fused, save=save, stamps=stamps)
    exec(compile(body, f"<SCA {arm} {mode}>", "exec"), ns)
    return MethodType(ns["forward"], m)


@torch.no_grad()
def main(args):
    inputs = []
    for budget, q, run in BUDGETS:
        path = Path(f"work_dirs/Thor_SCA_RealMasks_b{budget}") / run / "masks" / (TOKEN+".npy")
        ids = np.load(path, allow_pickle=False)
        if (ids.dtype.kind not in "iu" or ids.shape != (q,) or ids.min() < 0
                or ids.max() >= 40000 or len(np.unique(ids)) != q):
            raise ValueError(f"Wrong mask for Q={q}: {path}")
        inputs.append((budget, q, path, np.sort(ids.astype(np.int64))))

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ds, model, st, net, cfg, ckpt = setup(args.seed)
    enc = model.pts_bbox_head.transformer.encoder
    scas = [layer.attentions[1] for layer in enc.layers]
    if len(scas) != 6:
        raise RuntimeError("Expected six SCA layers")
    fused = extension(scas[0].deformable_attention, enc)

    cur, = [i for i, r in enumerate(ds.data_infos) if str(r["token"]) == TOKEN]
    info = ds.data_infos[cur]
    scene = str(info["scene_token"])
    prev = max(
        (i for i, r in enumerate(ds.data_infos)
         if str(r["scene_token"]) == scene and r["timestamp"] < info["timestamp"]),
        key=lambda i: ds.data_infos[i]["timestamp"],
    )
    prev_token = str(ds.data_infos[prev]["token"])
    (out/"run.json").write_text(json.dumps(dict(
        token=TOKEN, previous=prev_token, scene=scene, seed=args.seed, repeats=8,
        cfg=cfg, checkpoint=ckpt, tf32=False, gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), cuda=torch.version.cuda, git=w.git_head(),
    ), indent=2))

    summary = []
    for budget, q, path, ids in inputs:
        dest = out / f"b{budget}_Q{q}"
        dest.mkdir()
        (dest/"mask.txt").write_text(
            f"{path.resolve()}\n{hashlib.sha256(ids.tobytes()).hexdigest()}\n")
        refs, checks = {}, []
        expected = ({f"{kind}{i}" for kind in ("coords", "sca", "cache")
                     for i in range(6)} | {"encoder"})

        def record(arm, name, tensor):
            x = tensor.detach().to(device="cpu", copy=True).contiguous()
            if x.dtype != torch.float32:
                raise ValueError(f"{name}: expected FP32, got {x.dtype}")
            if arm == "A":
                if name in refs:
                    raise RuntimeError(f"Duplicate reference {name}")
                refs[name] = x
                return

            y = refs.pop(name)
            if x.shape != y.shape:
                raise ValueError(f"{name}: {x.shape} vs {y.shape}")
            bad = int((x.view(torch.int32) != y.view(torch.int32)).sum())
            checks.append(dict(tensor=name, shape=str(tuple(x.shape)),
                               bit_mismatches=bad, max_abs=float((x-y).abs().max())))
            if bad:
                write_csv(dest/"validation.csv", checks)
                raise RuntimeError(f"D2 bitwise mismatch: {checks[-1]}")

        stamps = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in scas]
        methods = {}
        for arm in ("A", "D2"):
            for mode in ("check", "main", "diag"):
                mods = []
                for i, sca in enumerate(scas):
                    m = sca.deformable_attention
                    capture = lambda x, arm=arm, i=i: record(arm, f"coords{i}", x)
                    fn = instrument(m, arm, mode, fused, capture, stamps[i])
                    if fn is not None:
                        mods.append((m, fn))
                methods[arm, mode] = mods

        def run(arm, mode):
            # Recreate identical temporal state before each measured forward.
            base._reset_temporal_state(model)
            st.update(mode="warm", indices=None, cache=None, pose=None,
                      warped=None, warped_layers=None)
            _, got = w.forward(net, ds, prev, scene, w.PAIR_SEED+prev, st)
            if got != prev_token:
                raise RuntimeError("Wrong preceding frame")
            st.update(mode="measure", indices=ids)

            with ExitStack() as stack:
                for m, fn in methods[arm, mode]:
                    stack.enter_context(patch.object(m, "forward", fn))
                if mode == "check":
                    modules = [(f"sca{i}", s) for i, s in enumerate(scas)] + [("encoder", enc)]
                    for name, mod in modules:
                        def hook(mod, inputs, y, name=name):
                            record(arm, name, y)
                        stack.callback(mod.register_forward_hook(hook).remove)
                _, got = w.forward(net, ds, cur, scene, w.PAIR_SEED+cur, st)

            r = st["record"]
            if got != TOKEN or r["n"] != q or r["layer_count"] != 6:
                raise RuntimeError("Wrong frame, query count or layer count")
            if mode == "check":
                for i, y in enumerate(st["cache"]):
                    record(arm, f"cache{i}", y)
                return
            if mode == "diag":
                return dict(
                    coord_ms=sum(a.elapsed_time(b) for a, b, c in stamps),
                    coord_sampler_ms=sum(a.elapsed_time(c) for a, b, c in stamps),
                )
            return dict(wrapper_ms=base.ms(r["total"]), core_ms=base.ms(r["core"]))

        run("A", "check")
        if set(refs) != expected:
            raise RuntimeError(f"Incomplete A validation: {set(refs) ^ expected}")
        run("D2", "check")
        if refs or {r["tensor"] for r in checks} != expected:
            raise RuntimeError("Incomplete D2 validation")
        write_csv(dest/"validation.csv", checks)
        print(f"PASS Q={q}: 19/19 tensors bitwise equal", flush=True)

        # Initialize both paths and timing events before collecting samples.
        for mode in ("main", "diag"):
            for arm in ("A", "D2"):
                run(arm, mode)

        rng = random.Random(f"{args.seed}/{TOKEN}/{q}")
        first = {}
        for mode in ("main", "diag"):
            first[mode] = ["A", "D2"]
            rng.shuffle(first[mode])

        rows, diffs = [], {}
        for rep in range(8):
            modes = ("main", "diag") if rep % 2 == 0 else ("diag", "main")
            for mode in modes:
                order = first[mode] if rep % 2 == 0 else first[mode][::-1]
                paired = {}
                for pos, arm in enumerate(order, 1):
                    paired[arm] = run(arm, mode)
                    for key, val in paired[arm].items():
                        rows.append(dict(repeat=rep+1, mode=mode, position=pos,
                                         arm=arm, metric=key, ms=val))
                for key in paired["A"]:
                    diffs.setdefault(key, []).append(paired["A"][key] - paired["D2"][key])

            write_csv(dest/"timings.partial.csv", rows)
            print(f"Q={q} paired {rep+1}/8", flush=True)

        (dest/"timings.partial.csv").rename(dest/"timings.csv")
        for key, delta in diffs.items():
            def arm_ms(arm):
                return median(r["ms"] for r in rows if r["metric"] == key and r["arm"] == arm)
            wins = sum(d > 0 for d in delta)
            summary.append(dict(q=q, budget=budget, metric=key, A_ms=arm_ms("A"),
                                D2_ms=arm_ms("D2"), gain_ms=median(delta),
                                faster=wins, repeats=8))
            print(f"Q={q} {key:<17} A={arm_ms('A'):.3f} D2={arm_ms('D2'):.3f} "
                  f"gain={median(delta):+.3f} ms faster={wins}/8", flush=True)

        write_csv(out/"summary.csv", summary)

    (out/"COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", default=3260233994, type=int)
    main(p.parse_args())
