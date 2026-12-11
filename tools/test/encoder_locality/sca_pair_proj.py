import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import torch.nn.functional as F
from generate_data import configure, snapshot, compare
from stream_ab import hooks, install, build_merge, make_fused


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


@torch.no_grad()
def main(a):
    if a.out.exists():
        raise FileExistsError(a.out)

    kernel = build_merge()
    with patch.object(hooks, "install", install):
        w, ds, pairs, model, st, net, _ = configure()

    tf32 = a.math == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32

    fused = make_fused(hooks.compact, lambda h, v: kernel(h, v, st["map"]))
    layers = model.pts_bbox_head.transformer.encoder.layers
    projs = [l.attentions[1].deformable_attention.value_proj for l in layers]
    if len(projs) != 6 or any(
        not isinstance(p, torch.nn.Linear) or p.weight.shape != (256, 256)
        or p.bias is None or p.weight.dtype != torch.float32 for p in projs
    ):
        raise RuntimeError("Expected six biased FP32 256x256 SCA projections")

    old = [p.forward for p in projs]
    packed = [
        (torch.cat([p.weight for p in projs[k:k+2]]),
         torch.cat([p.bias for p in projs[k:k+2]]))
        for k in (0, 2, 4)
    ]

    pair = pairs[a.scene]
    seed = w.PAIR_SEED + 3*a.scene
    ids = [w.query_ids(a.seed, a.scene+i*len(pairs), a.q) for i in range(2)]
    frames = [pair["measured"], pair["following"]]

    def warm():
        w.base._reset_temporal_state(model)
        st.update(mode="warm", variant="row6", check=False, indices=None,
                  cache=None, pose=None, map=None, output=None, projection=None)
        w.forward(net, ds, pair["previous"], pair["scene"], seed, st)

    def step(arm, i, check=False, diag=False):
        st.update(mode="measure", indices=ids[i], check=check, map=None)
        calls, spans = [], []
        saved = {}

        with ExitStack() as stack:
            stack.enter_context(patch.object(hooks, "compact", fused))

            for k, mod in enumerate(projs):
                def forward(x, k=k):
                    calls.append(k)
                    t = event() if diag else None

                    if arm == "separate":
                        y = old[k](x)
                        if diag:
                            spans.append(("gemm", t, event()))

                    elif k % 2 == 0:
                        wide = F.linear(x, *packed[k//2])
                        if diag:
                            end = event()
                            spans.append(("gemm", t, end))
                            t = end

                        left, right = wide.split(256, dim=-1)
                        y = left.contiguous()
                        saved["next"] = right.contiguous()

                        if diag:
                            spans.append(("split_copy", t, event()))
                        if check:
                            saved["input"] = x.detach().clone()

                    else:
                        if check:
                            torch.testing.assert_close(
                                x, saved.pop("input"), rtol=0, atol=0
                            )
                        y = saved.pop("next")

                    if check and arm == "paired":
                        torch.testing.assert_close(
                            y, old[k](x), rtol=1e-3, atol=1e-4
                        )
                    return y

                stack.enter_context(patch.object(mod, "forward", forward))

            wall, _ = w.forward(net, ds, frames[i], pair["scene"], seed+i+1, st)

        if calls != list(range(6)) or saved:
            raise RuntimeError(f"Unexpected projection order or unused output: {calls}")

        if check:
            return snapshot(st, torch.as_tensor(ids[i], device="cuda"))

        rec = st["record"]
        row = dict(wrapper_ms=w.base.ms(rec["total"]),
                   core_ms=w.base.ms(rec["core"]), e2e_ms=wall)
        if diag:
            for key in ("gemm", "split_copy"):
                row[key+"_ms"] = sum(
                    x.elapsed_time(y) for label, x, y in spans if label == key
                )
            row["proj_total_ms"] = row["gemm_ms"] + row["split_copy_ms"]
        return row

    arms = ("separate", "paired")

    # 单独校验两帧。此处的比较和拷贝不进入正式计时。
    for arm in arms:
        warm()
        seen = [step(arm, i, check=True) for i in range(2)]
        if arm == "separate":
            ref = seen
        else:
            error = max(compare(torch, x, y) for x, y in zip(ref, seen))
            print(f"PASS two consecutive frames, max_abs={error:.6g}", flush=True)
    del ref, seen
    st.update(output=None, projection=None)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["wrapper_ms", "core_ms", "e2e_ms",
               "gemm_ms", "split_copy_ms", "proj_total_ms"]

    with a.out.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "phase", "repeat", "arm", "frame", "q", "seed", "scene", "math", *metrics
        ])
        writer.writeheader()
        records = {}

        for phase, n in (("diagnostic", 2), ("timing", a.repeats)):
            for r in range(n):
                for arm in (arms if r % 2 == 0 else arms[::-1]):
                    warm()
                    for i, frame in enumerate(frames):
                        val = step(arm, i, diag=phase == "diagnostic")
                        records[phase, r, arm, i] = val
                        writer.writerow(dict(
                            phase=phase, repeat=r, arm=arm, frame=frame,
                            q=a.q, seed=a.seed, scene=pair["scene"],
                            math=a.math, **val
                        ))
                    handle.flush()

                print(f"{phase} {r+1}/{n}", flush=True)

            keys = metrics[3:] if phase == "diagnostic" else metrics[:3]
            for key in keys:
                def cost(r, arm):
                    return sum(records[phase, r, arm, i][key] for i in (0, 1)) / 2

                gains = [cost(r, arms[0]) - cost(r, arms[1]) for r in range(n)]
                print(f"{key:15} gain={median(gains):+.3f} ms/frame, "
                      f"faster={sum(g > 0 for g in gains)}/{n}", flush=True)

    print(a.out.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=int, choices=range(3), default=0)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--q", type=int, default=16384)
    p.add_argument("--math", choices=("ieee", "tf32"), default="ieee")
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not 0 < a.q < 40000 or not 0 <= a.seed < 2**32 or a.repeats < 2 or a.repeats % 2:
        p.error("Require positive selective Q, uint32 seed and even repeats >= 2")
    main(a)
