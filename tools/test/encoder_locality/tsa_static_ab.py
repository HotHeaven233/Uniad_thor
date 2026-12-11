import argparse
import csv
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


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


@torch.no_grad()
def main(a):
    if a.out.exists():
        raise FileExistsError(a.out)

    use_b = a.q == 256
    ext = build() if use_b else None
    kernel = build_merge()
    with patch.object(hooks, "install", install):
        w, ds, pairs, model, st, net, _ = configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    fused = make_fused(hooks.compact, lambda h, v: kernel(h, v, st["map"]))
    head = model.pts_bbox_head
    tr = head.transformer
    emb = head.bev_embedding.weight.detach()
    projs = [l.attentions[0].value_proj for l in tr.encoder.layers]
    if (tuple(emb.shape) != (40000, 256) or emb.dtype != torch.float32 or
        len(projs) != 6 or any(p.weight.shape != (256, 256) or p.bias is None for p in projs)):
        raise RuntimeError("Unexpected BEV embedding or TSA projection")

    orig = [p.forward for p in projs]

    # Six different layer weights. The bias is included exactly once in each table.
    tables = [p(emb).contiguous() for p in projs]
    torch.cuda.synchronize()

    pair = pairs[a.scene]
    seed = w.PAIR_SEED + 3 * a.scene
    frames = [pair["measured"], pair["following"]]
    ids = [w.query_ids(a.seed, a.scene + i * len(pairs), a.q) for i in range(2)]
    arms = ("native", "static")

    def warm():
        w.base._reset_temporal_state(model)
        st.update(mode="warm", variant="row6", check=False, indices=None,
                  cache=None, pose=None, map=None, projection=None, output=None)
        w.forward(net, ds, pair["previous"], pair["scene"], seed, st)

    def step(arm, i, check=False, diag=False):
        st.update(mode="measure", check=check, indices=ids[i], map=None)
        motion, calls, spans = [], [], []

        def capture_motion(module, inputs, output):
            motion.append(output.reshape(1, 256) * tr.use_can_bus)

        with ExitStack() as stack:
            stack.enter_context(patch.object(hooks, "compact", fused))
            if arm == "static":
                handle = tr.can_bus_mlp.register_forward_hook(capture_motion)
                stack.callback(handle.remove)

            if use_b:
                for layer in tr.encoder.layers:
                    sca = layer.attentions[1]

                    def spatial(*args, sca=sca, **kw):
                        return compact_sca(ext, False, sca, *args, **kw)

                    stack.enter_context(patch.object(sca, "forward", spatial))

            for k, p in enumerate(projs):
                def project(x, k=k, p=p):
                    calls.append(k)
                    start = event() if diag else None

                    if arm == "native":
                        y = orig[k](x)
                    else:
                        if tuple(x.shape) != (2, 40000, 256) or len(motion) != 1:
                            raise RuntimeError("Unexpected TSA queue or CAN bus call count")

                        if check and k == 0:
                            # Verify the assumed decomposition against the actual model input.
                            torch.testing.assert_close(x[1], emb + motion[0], rtol=0, atol=0)

                        y = x.new_empty(x.shape)
                        torch.addmm(p.bias, x[0], p.weight.T, out=y[0])
                        delta = F.linear(motion[0], p.weight)
                        torch.add(tables[k], delta, out=y[1])

                        if check:
                            torch.testing.assert_close(y, orig[k](x), rtol=1e-3, atol=1e-4)

                    if diag:
                        spans.append((start, event()))
                    return y

                stack.enter_context(patch.object(p, "forward", project))

            wall, _ = w.forward(net, ds, frames[i], pair["scene"], seed + i + 1, st)

        if calls != list(range(6)):
            raise RuntimeError(f"Unexpected TSA calls: {calls}")

        if check:
            return snapshot(st, torch.as_tensor(ids[i], device="cuda"))

        rec = st["record"]
        return dict(
            wrapper_ms=w.base.ms(rec["total"]),
            core_ms=w.base.ms(rec["core"]),
            e2e_ms=wall,
            proj_ms=sum(s.elapsed_time(e) for s, e in spans) if diag else "",
        )

    # Validate the individual projections, final BEV and six temporal caches.
    for arm in arms:
        warm()
        obs = [step(arm, i, check=True) for i in range(2)]
        if arm == "native":
            ref = obs
        else:
            err = max(compare(torch, x, y) for x, y in zip(ref, obs))
            print(f"PASS Q={a.q}, both frames, max_abs={err:.6g}", flush=True)
    del ref, obs
    st.update(output=None, projection=None)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", newline="") as f:
        writer = None
        results = {}
        for phase, n in (("diagnostic", 2), ("timing", a.repeats)):
            for r in range(n):
                for arm in (arms if r % 2 == 0 else arms[::-1]):
                    warm()
                    for i, frame in enumerate(frames):
                        val = step(arm, i, diag=phase == "diagnostic")
                        results[phase, r, arm, i] = val
                        row = dict(
                            phase=phase, repeat=r, arm=arm, q=a.q, seed=a.seed,
                            scene=pair["scene"], frame=frame, math="ieee",
                            sca="B" if use_b else "A", **val,
                        )
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    f.flush()
                print(f"{phase} {r+1}/{n}", flush=True)

            keys = ["proj_ms"] if phase == "diagnostic" else ["wrapper_ms", "core_ms", "e2e_ms"]
            for key in keys:
                def times(arm):
                    return [
                        sum(results[phase, r, arm, i][key] for i in (0, 1)) / 2
                        for r in range(n)
                    ]

                x, y = times("native"), times("static")
                gains = [u - v for u, v in zip(x, y)]
                print(
                    f"Q={a.q} {key:11} native={median(x):.3f} static={median(y):.3f} "
                    f"gain={median(gains):+.3f} ms faster={sum(v > 0 for v in gains)}/{n}",
                    flush=True,
                )
    print(a.out.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--q", type=int, choices=(256, 4096, 16384), required=True)
    p.add_argument("--scene", type=int, choices=range(3), default=0)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not 0 <= a.seed < 2**32 or a.repeats < 2 or a.repeats % 2:
        p.error("Expected uint32 seed and an even repeat count >= 2")
    main(a)
