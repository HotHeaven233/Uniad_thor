import argparse
import csv
import importlib
import itertools
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch.nn.functional as F
from run_sca_apb import (
    build, build_merge, compact_sca, compare, configure,
    hooks, install, make_fused, snapshot,
)


def hybrid(ext, sca, native, args, kw, geometry, check):
    m = sca.deformable_attention
    scope = importlib.import_module(type(m).__module__)
    sampler = scope.MultiScaleDeformableAttnFunction_fp32
    counts = kw["bev_mask"][:, 0].any(-1).sum(-1)

    # Record the split for this exact frame and layer during validation.
    if check:
        shapes = kw["spatial_shapes"].tolist()
        sizes = [h * w for h, w in shapes]
        starts = list(itertools.accumulate([0] + sizes))
        if len(sizes) != 4 or kw["level_start_index"].tolist() != starts[:-1]:
            raise ValueError(f"Unexpected FPN layout: {shapes}")
        geometry[:] = [sizes[0], sum(sizes)]
    cut, total = geometry

    def deform(query, key=None, value=None, reference_points=None,
               spatial_shapes=None, level_start_index=None, **extra):
        b, n, c = query.shape
        h, l, p = m.num_heads, m.num_levels, m.num_points
        z = reference_points.size(-2)
        if (value.shape != (b, total, c) or l != 4 or c % h or p % z
                or not m.batch_first or query.dtype != torch.float32
                or extra.get("key_padding_mask") is not None
                or extra.get("query_pos") is not None):
            raise ValueError("Unsupported SCA layout")

        # Normalize across all levels and points before splitting.
        wt = m.attention_weights(query).reshape(b, n, h, l*p)
        wt = wt.softmax(-1).reshape(b, n, h, l, p)
        off = m.sampling_offsets(query).reshape(b, n, h, l, p, 2)
        xy = (off / spatial_shapes.flip(-1).to(off.dtype).reshape(1, 1, 1, l, 1, 2)).reshape(
            b, n, h, l, p//z, z, 2
        )
        xy = (xy + reference_points[:, :, None, None, None, :, :]).reshape(
            b, n, h, l, p, 2
        )

        # L1-L3: project image features, then sample all three levels in one call.
        coarse = m.value_proj(value[:, cut:]).reshape(
            b, total-cut, h, c//h
        ).contiguous()
        out = sampler.apply(
            coarse, spatial_shapes[1:].contiguous(),
            (level_start_index[1:] - cut).contiguous(),
            xy[:, :, :, 1:].contiguous(), wt[:, :, :, 1:].contiguous(),
            m.im2col_step,
        )

        # L0: sample raw input features for visible camera/query pairs.
        valid = torch.arange(n, device=query.device)[None, :] < counts[:, None]
        cam, row = valid.nonzero(as_tuple=True)
        start0 = level_start_index[:1].contiguous()
        # The existing per-pair pool kernel does not dereference prefix.
        raw, mass = ext.pool(
            value.contiguous(), xy[cam, row, :, 0:1].contiguous(),
            wt[cam, row, :, 0:1].contiguous(), spatial_shapes[:1].contiguous(),
            start0, cam.contiguous(), start0, False,
        )

        proj = m.value_proj
        matrix = proj.weight.reshape(h, c//h, c).transpose(1, 2)
        fine = torch.bmm(raw, matrix)
        if proj.bias is not None:
            fine = torch.addcmul(
                fine, mass[:, :, None], proj.bias.reshape(h, 1, c//h)
            )
        fine = fine.transpose(0, 1).reshape(cam.numel(), c)

        # Each (cam,row) is unique. The normal SCA outer forward subsequently
        # averages over cameras and applies its output projection exactly once.
        out[cam, row] = out[cam, row] + fine
        return out

    with patch.object(m, "forward", deform):
        return native(*args, **kw)


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


@torch.no_grad()
def main(a):
    a.out.parent.mkdir(parents=True, exist_ok=True)
    partial = a.out.with_suffix(".partial.csv")
    if a.out.exists() or partial.exists():
        raise FileExistsError(f"Choose a fresh output: {a.out}")

    ext, merge = build(), build_merge()
    with patch.object(hooks, "install", install):
        w, ds, pairs, model, st, net, _ = configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    fused = make_fused(hooks.compact, lambda x, y: merge(x, y, st["map"]))
    head = model.pts_bbox_head
    tr = head.transformer
    layers = list(tr.encoder.layers)
    projs = [layer.attentions[0].value_proj for layer in layers]
    emb = head.bev_embedding.weight.detach()
    tables = [p(emb).contiguous() for p in projs]
    torch.cuda.synchronize()

    pair = pairs[a.scene]
    frames = [pair["measured"], pair["following"]]
    ids = [w.query_ids(a.seed, a.scene+i*len(pairs), a.q) for i in range(2)]
    seed = w.PAIR_SEED + 3*a.scene
    geom = {(i, k): [] for i in range(2) for k in range(len(layers))}
    arms = ("native", "post", "mixed")
    orders = list(itertools.permutations(arms))

    def warm():
        w.base._reset_temporal_state(model)
        st.update(mode="warm", variant="row6", check=False, indices=None,
                  cache=None, pose=None, map=None, projection=None, output=None)
        w.forward(net, ds, pair["previous"], pair["scene"], seed, st)

    def step(arm, i, check=False, diag=False):
        st.update(mode="measure", check=check, indices=ids[i], map=None)
        motion, hits, spans = [], [], []

        with ExitStack() as stack:
            stack.enter_context(patch.object(hooks, "compact", fused))

            def take_motion(mod, inputs, output):
                motion.append(output.reshape(1, -1) * tr.use_can_bus)

            handle = tr.can_bus_mlp.register_forward_hook(take_motion)
            stack.callback(handle.remove)

            for k, (layer, p) in enumerate(zip(layers, projs)):
                def static(x, k=k, p=p):
                    if len(motion) != 1 or x.shape != (2, *emb.shape):
                        raise ValueError("Unexpected TSA layout")
                    y = torch.empty_like(x, memory_format=torch.contiguous_format)
                    torch.addmm(p.bias, x[0], p.weight.T, out=y[0])
                    torch.add(tables[k], F.linear(motion[0], p.weight), out=y[1])
                    return y

                stack.enter_context(patch.object(p, "forward", static))
                sca = layer.attentions[1]
                native = sca.forward

                def spatial(*args, k=k, sca=sca, native=native, **kw):
                    hits.append(k)
                    begin = event() if diag else None
                    if arm == "native":
                        y = native(*args, **kw)
                    elif arm == "post":
                        y = compact_sca(ext, False, sca, *args, **kw)
                    else:
                        y = hybrid(ext, sca, native, args, kw, geom[i, k], check)
                    if diag:
                        spans.append((begin, event()))
                    if check and arm != "native":
                        ref = native(*args, **kw)
                        try:
                            torch.testing.assert_close(y, ref, rtol=1e-3, atol=1e-4)
                        except AssertionError as err:
                            raise AssertionError(
                                f"{arm}, frame={frames[i]}, layer={k}: {err}"
                            ) from err
                    return y

                stack.enter_context(patch.object(sca, "forward", spatial))
            wall, _ = w.forward(net, ds, frames[i], pair["scene"], seed+i+1, st)

        if hits != list(range(len(layers))):
            raise RuntimeError(f"Unexpected SCA calls: {hits}")
        if check:
            return snapshot(st, torch.as_tensor(ids[i], device="cuda"))
        rec = st["record"]
        return dict(
            sca_ms=sum(s.elapsed_time(e) for s, e in spans) if diag else "",
            core_ms=w.base.ms(rec["core"]),
            wrapper_ms=w.base.ms(rec["total"]),
            e2e_ms=wall,
        )

    for arm in arms:
        warm()
        obs = [step(arm, i, check=True) for i in range(2)]
        if arm == "native":
            refs = obs
        else:
            err = max(compare(torch, x, y) for x, y in zip(refs, obs))
            print(f"PASS {arm} Q={a.q}, both frames, max_abs={err:.6g}", flush=True)
    del refs, obs
    st.update(output=None, projection=None)

    rows = {}
    with partial.open("x", newline="") as f:
        writer = None
        for phase, repeats in (("diag", 3), ("timing", a.repeats)):
            for r in range(repeats):
                order = arms[r:]+arms[:r] if phase == "diag" else orders[r % 6]
                for arm in order:
                    warm()
                    for i, frame in enumerate(frames):
                        val = step(arm, i, diag=phase == "diag")
                        rows[phase, r, arm, i] = val
                        row = dict(phase=phase, repeat=r, arm=arm, q=a.q,
                                   seed=a.seed, scene=pair["scene"], frame=frame, **val)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
                print(f"{phase} {r+1}/{repeats}", flush=True)

            metrics = ["sca_ms"] if phase == "diag" else ["wrapper_ms", "core_ms", "e2e_ms"]
            for key in metrics:
                times = {
                    arm: [sum(rows[phase, r, arm, i][key] for i in (0, 1))/2
                          for r in range(repeats)]
                    for arm in arms
                }
                for arm in arms:
                    print(f"Q={a.q} {key} {arm}={median(times[arm]):.3f} ms")
                baselines = [
                    ("native", times["native"]),
                    ("post", times["post"]),
                    ("best", list(map(min, times["native"], times["post"]))),
                ]
                for label, base in baselines:
                    delta = [x-y for x, y in zip(base, times["mixed"])]
                    print(f"Q={a.q} {key} {label}->mixed gain={median(delta):+.3f} ms "
                          f"faster={sum(x > 0 for x in delta)}/{repeats}", flush=True)

    partial.rename(a.out)
    print(a.out.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--q", type=int, required=True)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--scene", type=int, choices=range(3), default=0)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not 0 < a.q < 40000 or not 0 <= a.seed < 2**32 or a.repeats < 1:
        p.error("Invalid Q, seed or repeat count")
    main(a)
