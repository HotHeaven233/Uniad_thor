import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--run-dir", type=Path, required=True)
p.add_argument("--metric", choices=["wrapper_ms", "core_ms"], default="wrapper_ms")
p.add_argument("--xscale", choices=["log", "linear"], default="log")
a = p.parse_args()
d = a.run_dir

if not (d / "DONE").exists():
    p.error("Data collection has not finished")

cfg = json.loads((d / "settings.json").read_text())
cut = json.loads((d / "calibration.json").read_text())["threshold"]
groups = defaultdict(dict)

with (d / "raw.csv").open(newline="") as f:
    for r in csv.DictReader(f):
        key = (int(r["point"]), int(r["q"]), int(r["scene"]), int(r["frame"]))
        groups[key][int(r["repeat"]), r["mode"]] = float(r[a.metric])

if len(groups) != 100 or len({k[1] for k in groups}) != 100 or min(k[1] for k in groups) <= 0:
    raise ValueError("Expected 100 distinct positive workloads")

out = []
for (i, q, s, frame), t in sorted(groups.items(), key=lambda kv: kv[0][1]):
    base = [t[r, "A"] for r in range(cfg["repeats"])]
    opt = [t[r, "adaptive"] for r in range(cfg["repeats"])]
    out.append(dict(
        point=i, q=q, scene=s, frame=frame, path="B" if q <= cut else "A",
        before_ms=median(base), after_ms=median(opt),
        paired_gain_ms=median([x-y for x, y in zip(base, opt)]),
    ))

with (d / f"summary_{a.metric}.csv").open("w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=out[0])
    wr.writeheader()
    wr.writerows(out)

colors = {"before_ms": "#386cb0", "after_ms": "#ca552a"}
labels = {"before_ms": "Native A", "after_ms": "Adaptive B/A"}
axisname = "Encoder wrapper latency (ms)" if a.metric == "wrapper_ms" else "Encoder core latency (ms)"
q = [r["q"] for r in out]
ymin = min(min(r["before_ms"], r["after_ms"]) for r in out)
ymax = max(max(r["before_ms"], r["after_ms"]) for r in out)
pad = max(1., (ymax-ymin)*.06)

for tag, cols in (("before", ["before_ms"]), ("after", ["after_ms"]),
                  ("compare", ["before_ms", "after_ms"])):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for col in cols:
        ax.scatter(q, [r[col] for r in out], s=23, alpha=.78, color=colors[col],
                   marker="o" if col == "before_ms" else "^", label=labels[col])
    if tag != "before" and cut > 0:
        ax.axvline(cut, color=".4", ls="--", lw=1, label=f"B threshold = {cut}")
    ax.set(xscale=a.xscale, xlabel=f"Active BEV queries ({a.xscale} scale)",
           ylabel=axisname, ylim=(ymin-pad, ymax+pad))
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / f"{tag}_{a.metric}_{a.xscale}.png", dpi=220)
    plt.close(fig)

for path in ("B", "A"):
    gains = [x["paired_gain_ms"] for x in out if x["path"] == path]
    if gains:
        print(f"route {path}: {len(gains)} points, median paired gain {median(gains):+.3f} ms")
print(d.resolve())
