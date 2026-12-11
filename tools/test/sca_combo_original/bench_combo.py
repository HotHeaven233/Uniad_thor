import argparse
import hashlib
import json
import random
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch

TEST = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TEST/"sca_d2_original"))
from bench import extension
from run_four import base, setup, w, write_csv
from four_ops import cached_geometry, inner_c, outer_c, section, shared, variant


def outer_combo(src):
    # C consumes the original per-query features and the camera row indices.
    src = outer_c(src)
    # B supplies those same indices, packed references and normalization counts.
    src = section(src, "    indexes = []", "    num_cams, l, bs, embed_dims",
                  "    indexes, max_len, reference_points_rebatch, count = "
                  "cached_geometry(cache, reference_points_cam, bev_mask)\n")
    return section(src, "    count = bev_mask.sum", "    slots = slots /", "")


def inner_combo(src):
    # C predicts and expands offsets/weights. D2 consumes the expanded offsets.
    # The existing native MMCV sampler dispatch is preserved.
    return section(inner_c(src), "    if reference_points.shape[-1] == 2:",
                   "    if torch.cuda.is_available() and value.is_cuda:",
                   "    sampling_locations = fused(reference_points, sampling_offsets, spatial_shapes)\n")


@torch.no_grad()
def main(a):
    cases = []
    for path in a.mask:
        ids = np.load(path, allow_pickle=False)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < len(ids) < 40000
                or ids.min() < 0 or ids.max() >= 40000 or len(np.unique(ids)) != len(ids)):
            raise ValueError(f"Invalid mask: {path}")
        cases.append((path.resolve(), np.sort(ids.astype(np.int64))))

    a.out.mkdir(parents=True, exist_ok=False)
    ds, model, st, net, cfg, ckpt = setup(a.seed)
    enc = model.pts_bbox_head.transformer.encoder
    scas = [layer.attentions[1] for layer in enc.layers]
    if len(scas) != 6:
        raise ValueError("Expected six SCA layers")

    fused = extension(scas[0].deformable_attention, enc)
    cache, mods = [], []
    for sca in scas:
        m = sca.deformable_attention
        if not m.batch_first or sca.num_cams != 6:
            raise ValueError("Expected six cameras and batch-first attention")
        mods.extend([
            (sca, variant(sca, outer_combo, cached_geometry=cached_geometry, cache=cache)),
            (m, variant(m, inner_combo, shared=shared, fused=fused)),
        ])

    (a.out/"run.json").write_text(json.dumps(dict(
        seed=a.seed, repeats=8, config=cfg, checkpoint=ckpt, git=w.git_head(),
        gpu=torch.cuda.get_device_name(), tf32=False, torch=str(torch.__version__),
        cuda=torch.version.cuda, strict_bits=a.strict_bits,
        masks=[str(p) for p, _ in cases]), indent=2))

    summary = []
    for case, (path, ids) in enumerate(cases):
        token, q = path.stem, len(ids)
        cur, = [i for i, d in enumerate(ds.data_infos) if str(d["token"]) == token]
        info = ds.data_infos[cur]
        scene = str(info["scene_token"])
        prev = max(
            (i for i, d in enumerate(ds.data_infos)
             if str(d["scene_token"]) == scene and d["timestamp"] < info["timestamp"]),
            key=lambda i: ds.data_infos[i]["timestamp"],
        )
        prev_token = str(ds.data_infos[prev]["token"])
        dest = a.out/f"{case:02d}_Q{q}_{token}"
        dest.mkdir()
        (dest/"input.json").write_text(json.dumps(dict(
            mask=str(path), token=token, q=q, scene=scene, previous=prev_token,
            ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest()), indent=2))

        refs, checks = {}, []
        expected = {"encoder"} | {f"{kind}{i}" for kind in ("sca", "cache") for i in range(6)}

        def save(arm, name, tensor):
            x = tensor.detach().to(device="cpu", copy=True).contiguous()
            if x.dtype != torch.float32:
                raise ValueError(f"Expected FP32: {name}")
            if arm == "A":
                if name in refs:
                    raise RuntimeError(f"Duplicate output: {name}")
                refs[name] = x
                return

            ref = refs.pop(name)
            if ref.shape != x.shape:
                raise ValueError(f"Shape mismatch: {name}")
            diff = int((ref.view(torch.int32) != x.view(torch.int32)).sum())
            bad = int((~torch.isclose(x, ref, rtol=1e-3, atol=1e-4)).sum())
            checks.append(dict(tensor=name, bit_mismatches=diff, outside_tol=bad,
                               max_abs=float((x-ref).abs().max())))
            if bad or (a.strict_bits and diff):
                write_csv(dest/"validation.csv", checks)
                raise ValueError(f"Numerical check failed: {checks[-1]}")

        def step(arm, check=False):
            # B's geometry is rebuilt inside the first measured SCA layer every frame.
            cache.clear()
            base._reset_temporal_state(model)
            st.update(mode="warm", indices=None, cache=None, pose=None,
                      warped=None, warped_layers=None)
            _, warm_token = w.forward(net, ds, prev, scene, w.PAIR_SEED+prev, st)
            if warm_token != prev_token:
                raise RuntimeError("Wrong history frame")
            st.update(mode="measure", indices=ids)

            geom = []
            def verify_geom(mod, args, kw):
                pair = kw["reference_points_cam"], kw["bev_mask"]
                if not geom:
                    geom.extend(x.detach().clone() for x in pair)
                elif not all(torch.equal(x, y) for x, y in zip(pair, geom)):
                    raise RuntimeError("Geometry changed within frame")

            with ExitStack() as stack:
                if arm == "BCD2":
                    for mod, fn in mods:
                        stack.enter_context(patch.object(mod, "forward", fn))
                if check:
                    for layer in scas:
                        handle = layer.register_forward_pre_hook(verify_geom, with_kwargs=True)
                        stack.callback(handle.remove)
                    modules = [(f"sca{i}", s) for i, s in enumerate(scas)] + [("encoder", enc)]
                    for name, mod in modules:
                        def hook(mod, args, out, name=name):
                            save(arm, name, out)
                        stack.callback(mod.register_forward_hook(hook).remove)
                wall, got = w.forward(net, ds, cur, scene, w.PAIR_SEED+cur, st)

            r = st["record"]
            if (got != token or r["n"] != q or r["layer_count"] != 6
                    or len(cache) != int(arm == "BCD2")):
                raise RuntimeError("Frame, Q, layer count or B cache mismatch")
            if check:
                for i, x in enumerate(st["cache"]):
                    save(arm, f"cache{i}", x)
                return

            return dict(wrapper_ms=base.ms(r["total"]), core_ms=base.ms(r["core"]),
                        e2e_ms=wall)

        step("A", True)
        if set(refs) != expected:
            raise RuntimeError("Missing A validation outputs")
        step("BCD2", True)
        if refs or {r["tensor"] for r in checks} != expected:
            raise RuntimeError("Incomplete BCD2 validation")
        write_csv(dest/"validation.csv", checks)
        bits = sum(r["bit_mismatches"] == 0 for r in checks)
        print(f"PASS {token[:8]} Q={q} tolerance=13/13 bitwise={bits}/13", flush=True)

        order = ["A", "BCD2"]
        random.Random(f"{a.seed}/{token}/{q}").shuffle(order)
        for arm in order:
            step(arm)

        rows, rounds = [], []
        for i in range(8):
            pair = {}
            for pos, arm in enumerate(order if i % 2 == 0 else order[::-1], 1):
                pair[arm] = step(arm)
                rows.append(dict(repeat=i+1, position=pos, arm=arm, **pair[arm]))
            rounds.append(pair)
            write_csv(dest/"timings.partial.csv", rows)
            print(f"{token[:8]} Q={q} paired {i+1}/8", flush=True)
        (dest/"timings.partial.csv").rename(dest/"timings.csv")

        for metric in rounds[0]["A"]:
            old = [r["A"][metric] for r in rounds]
            new = [r["BCD2"][metric] for r in rounds]
            gain = [x-y for x, y in zip(old, new)]
            pct = median(100*(1-y/x) for x, y in zip(old, new))
            wins = sum(d > 0 for d in gain)
            summary.append(dict(
                token=token, q=q, metric=metric, A_ms=median(old), BCD2_ms=median(new),
                gain_ms=median(gain), gain_pct=pct, faster=wins, repeats=8,
                bitwise_outputs=bits))
            print(f"{token[:8]} Q={q} {metric} A={median(old):.3f} BCD2={median(new):.3f} "
                  f"gain={median(gain):+.3f} ms ({pct:+.2f}%) faster={wins}/8", flush=True)
        write_csv(a.out/"summary.csv", summary)
    (a.out/"COMPLETE").write_text("ok\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mask", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--strict-bits", action="store_true")
    main(p.parse_args())
