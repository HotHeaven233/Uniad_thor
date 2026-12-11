import argparse
import csv
import json
import random
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, required=True)
p.add_argument("--run-dir", type=Path, required=True)
p.add_argument("--repeats", type=int, default=4)
a = p.parse_args()
if not 0 <= a.seed < 2**32 or a.repeats < 2 or a.repeats % 2:
    p.error("Use a uint32 seed and an even repeat count >= 2")

d = a.run_dir
d.mkdir(parents=True, exist_ok=True)
cfg = dict(version=1, seed=a.seed, repeats=a.repeats, math="ieee")


def put(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, default=str))
    temp.replace(path)


if (d / "settings.json").exists() and json.loads((d / "settings.json").read_text()) != cfg:
    raise SystemExit("Settings differ; use another run directory")
if (d / "DONE").exists():
    print("Using completed data:", d)
    raise SystemExit
put(d / "settings.json", cfg)

import numpy as np
import torch
from run_sca_apb import (
    build, build_merge, install, hooks, configure, make_fused,
    compact_sca, compare, snapshot,
)

ext, merge = build(), build_merge()
with patch.object(hooks, "install", install):
    w, ds, pairs, model, st, net, env = configure()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

layers = [l.attentions[1] for l in model.pts_bbox_head.transformer.encoder.layers]
native = [l.forward for l in layers]
fused = make_fused(hooks.compact, lambda h, v: merge(h, v, st["map"]))

rng = random.Random(a.seed)
bands = [(32, 256), (257, 1024), (1025, 4096), (4097, 39999)]
qs = [q for lo, hi in bands for q in rng.sample(range(lo, hi + 1), 25)]
rng.shuffle(qs)
scenes = [1, 2] * 50
rng.shuffle(scenes)

plan = [
    dict(point=i, q=q, scene=s, frame=pairs[s]["measured"])
    for i, (q, s) in enumerate(zip(qs, scenes))
]
meta = json.loads(json.dumps(
    dict(points=plan, pairs=pairs, env=dict(env, tf32=False)), default=str
))
if (d / "plan.json").exists() and json.loads((d / "plan.json").read_text()) != meta:
    raise SystemExit("Model/environment/frame plan changed; use another directory")
put(d / "plan.json", meta)

ids = [w.query_ids(a.seed, 100 + i, q) for i, q in enumerate(qs)]
np.savez_compressed(d / "query_ids.npz", **{f"p{i}": v for i, v in enumerate(ids)})


def warm(s):
    st.update(mode="warm", variant="row6", check=False, indices=None,
              cache=None, pose=None, map=None, output=None, projection=None)
    w.base._reset_temporal_state(model)
    w.forward(net, ds, pairs[s]["previous"], pairs[s]["scene"], w.PAIR_SEED + 3*s, st)


def step(s, idx, mode, threshold, follow=False, check=False):
    st.update(mode="measure", indices=idx, check=check, map=None)
    frame = pairs[s]["following" if follow else "measured"]
    used = []

    with ExitStack() as stack:
        stack.enter_context(patch.object(hooks, "compact", fused))
        for layer, old in zip(layers, native):
            def forward(*args, layer=layer, old=old, **kw):
                q = args[0].shape[1]
                use_b = mode == "B" or (mode == "adaptive" and q <= threshold)
                used.append("B" if use_b else "A")
                if use_b:
                    return compact_sca(ext, False, layer, *args, **kw)
                return old(*args, **kw)

            stack.enter_context(patch.object(layer, "forward", forward))

        wall, _ = w.forward(
            net, ds, frame, pairs[s]["scene"],
            w.PAIR_SEED + 3*s + 1 + int(follow), st
        )

    if len(used) != 6 or len(set(used)) != 1:
        raise RuntimeError(f"Unexpected SCA path: {used}")

    if check:
        return snapshot(st, torch.as_tensor(idx, device="cuda"))

    rec = st["record"]
    return dict(
        path=used[0],
        wrapper_ms=w.base.ms(rec["total"]),
        core_ms=w.base.ms(rec["core"]),
        e2e_ms=wall,
    )


def paired(s, idx, modes, threshold, offset, n):
    rows = []
    for r in range(n):
        order = modes if (r + offset) % 2 == 0 else modes[::-1]
        for k, mode in enumerate(order):
            warm(s)
            result = step(s, idx, mode, threshold)
            rows.append(dict(repeat=r, order=k, mode=mode, **result))
    return rows


# 独立场景标定阈值，正式测试不再修改它。
cal = d / "calibration.json"
if not cal.exists():
    trials = []
    cutoff = 0
    consecutive = True

    for k, q in enumerate((32, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096)):
        idx = w.query_ids(a.seed, 10000 + k, q)
        if k == 0:
            for mode in ("A", "B"):
                warm(0)
                step(0, idx, mode, 0)

        rows = paired(0, idx, ("A", "B"), 0, k, 4)
        times = {(x["repeat"], x["mode"]): x["wrapper_ms"] for x in rows}
        gains = [times[r, "A"] - times[r, "B"] for r in range(4)]
        wins = sum(g > 0 for g in gains)

        # 保守阈值：从小 Q 开始，连续满足中位收益为正且至少 3/4 轮更快。
        consecutive = consecutive and median(gains) > 0 and wins >= 3
        if consecutive:
            cutoff = q
        trials.append(dict(q=q, gain_ms=median(gains), raw=rows))
        print(f"cal Q={q}: gain={median(gains):+.3f} ms, faster {wins}/4", flush=True)

    put(cal, dict(threshold=cutoff, trials=trials))

cutoff = json.loads(cal.read_text())["threshold"]
print("Frozen B threshold:", cutoff, flush=True)

# 在两个正式测试场景上各选一个走 B 的点，检查连续两帧输出与缓存。
for s in (1, 2):
    candidates = [i for i, q in enumerate(qs) if q <= cutoff and scenes[i] == s]
    if not candidates:
        continue

    i = max(candidates, key=lambda j: qs[j])
    nxt = w.query_ids(a.seed, 20000 + i, qs[i])
    for mode in ("A", "adaptive"):
        warm(s)
        obs = [
            step(s, idx, mode, cutoff, follow=bool(k), check=True)
            for k, idx in enumerate((ids[i], nxt))
        ]
        if mode == "A":
            ref = obs
        else:
            err = max(compare(torch, x, y) for x, y in zip(ref, obs))
            print(f"PASS scene={s}, Q={qs[i]}, two frames, max_abs={err:.6g}", flush=True)
    del ref, obs

# 每完成一个点立即保存。相同目录中断重跑时会续跑。
cp = d / "points"
cp.mkdir(exist_ok=True)
allrows = []

for pt, idx in zip(plan, ids):
    i = pt["point"]
    target = cp / f"{i:03d}.json"
    if not target.exists():
        rows = paired(pt["scene"], idx, ("A", "adaptive"), cutoff, i, a.repeats)
        put(target, [dict(**pt, **x) for x in rows])
    allrows.extend(json.loads(target.read_text()))
    path = "B" if pt["q"] <= cutoff else "A"
    print(f"[{i+1}/100] Q={pt['q']} route={path}", flush=True)

with (d / "raw.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(allrows[0]))
    writer.writeheader()
    writer.writerows(allrows)

(d / "DONE").write_text("ok\n")
print(d.resolve())
