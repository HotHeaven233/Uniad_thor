import csv
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import sca_route_eval as ev

root = Path(sys.argv[1]).resolve()
seed, cap = 3260233994, 8

with (root / "inventory.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))

groups = {}
for row in rows:
    if 1536 <= int(row["q"]) <= 2560 and int(row["e"]) > 0:
        groups.setdefault(row["scene"], []).append(row)

if len(groups) != 2:
    raise SystemExit(f"Expected two eligible scenes, got {len(groups)}")

rng = np.random.default_rng(seed)
sample = []
for scene in sorted(groups):
    group = sorted(groups[scene], key=lambda r: r["token"])
    picked = rng.permutation(len(group))[:cap]
    sample.extend(group[i] for i in picked)

    ratios = [int(r["e"]) / int(r["q"]) for r in group]
    peak = [int(r["m"]) / int(r["q"]) for r in group]
    print(f"{scene[:8]}: eligible={len(group)}, selected={len(picked)}, "
          f"E/Q={min(ratios):.3f}..{max(ratios):.3f}, "
          f"M/Q={min(peak):.3f}..{max(peak):.3f}", flush=True)

for held in sorted(groups):
    out = root / "two_scene_cap8" / held
    out.mkdir(parents=True, exist_ok=True)
    plan = [dict(r, split="test" if r["scene"] == held else "train")
            for r in sample]
    args = SimpleNamespace(out=out, seed=seed, lo=1536, hi=2560,
                           per_scene=cap, repeats=6)
    print("Testing on scene", held, flush=True)
    with patch.object(ev, "select", return_value=plan):
        ev.bench(args)
