import argparse
import csv
import fcntl
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

N, LOW, STOP, BATCH = 100, 32, 40000, 10
WORKER = Path(__file__).resolve().with_name("bench_combo.py")


def digest(ids):
    return hashlib.sha256(ids.tobytes()).hexdigest()


def plan(root, seed, source):
    path = root / "plan.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["seed"] != seed or (source and saved["source"] != str(source.resolve())):
            raise ValueError("Run directory belongs to a different seed or frame manifest")
        return saved["points"]

    if source is None:
        raise ValueError("First run requires --frames pointing to the cross-scene manifest.json")
    rows = json.loads(source.read_text())["rows"]
    frames = sorted({(r["scene"], r["token"]) for r in rows})
    if not frames:
        raise ValueError("Empty frame list")

    q_rng = random.Random(f"count/{seed}")
    frame_rng = random.Random(f"frames/{seed}")
    points = []

    for i in range(N):
        # Each contiguous group of 12 Q strata uses all 12 pilot frames once
        # when the frame manifest contains the six scenes and two frames each.
        if i % len(frames) == 0:
            cycle = frames.copy()
            frame_rng.shuffle(cycle)
        scene, token = cycle[i % len(frames)]

        q = q_rng.randrange(LOW+i*(STOP-LOW)//N, LOW+(i+1)*(STOP-LOW)//N)
        rng = np.random.default_rng(np.random.SeedSequence([seed, i, q]))
        ids = np.sort(rng.choice(STOP, q, replace=False)).astype(np.int64)

        # bench_combo uses the filename stem to identify the real frame.
        mask = root / "masks" / f"{i:03d}" / (token+".npy")
        mask.parent.mkdir(parents=True, exist_ok=True)
        np.save(mask, ids, allow_pickle=False)
        points.append(dict(point=i, scene=scene, token=token, q=q,
                           mask=str(mask.relative_to(root)), ids_sha256=digest(ids)))

    # Decouple execution order from Q.
    random.Random(f"order/{seed}").shuffle(points)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(seed=seed, source=str(source.resolve()),
                                  q_min=LOW, q_max=STOP-1, points=points), indent=2))
    tmp.replace(path)
    return points


def collect(root, seed, points):
    complete = []
    for start in range(0, N, BATCH):
        group = points[start:start+BATCH]
        batch = root / f"batch_{start//BATCH:02d}"
        batch.mkdir(exist_ok=True)
        masks = [root/p["mask"] for p in group]

        for p, mask in zip(group, masks):
            ids = np.load(mask, allow_pickle=False)
            if ids.shape != (p["q"],) or digest(ids) != p["ids_sha256"]:
                raise ValueError(f"Mask changed: {mask}")

        done = list(batch.glob("trial_*/data/COMPLETE"))
        if len(done) > 1:
            raise RuntimeError(f"Multiple completed trials in {batch}")
        if done:
            data = done[0].parent
            print("Reusing", batch.name, flush=True)
        else:
            data = Path(tempfile.mkdtemp(prefix="trial_", dir=batch)) / "data"
            print(f"Running {batch.name}, 10 points × 8 paired repeats", flush=True)
            subprocess.run([sys.executable, "-u", str(WORKER), "--out", str(data),
                            "--seed", str(seed), "--mask", *map(str, masks)], check=True)

        if not (data/"COMPLETE").is_file():
            raise RuntimeError(f"Incomplete batch: {data}")
        with (data/"summary.csv").open(newline="") as f:
            stats = {(r["token"], int(r["q"])): r for r in csv.DictReader(f)
                     if r["metric"] == "wrapper_ms"}
        if len(stats) != len(group):
            raise ValueError(f"Unexpected number of points in {data}")

        for idx, p in enumerate(group):
            d = data / f"{idx:02d}_Q{p['q']}_{p['token']}"
            meta = json.loads((d/"input.json").read_text())
            if meta["ids_sha256"] != p["ids_sha256"] or meta["scene"] != p["scene"]:
                raise ValueError(f"Input mismatch: {d}")
            r = stats[p["token"], p["q"]]
            if int(r["repeats"]) != 8:
                raise ValueError(f"Incomplete timing: {d}")
            fields = ("A_ms", "BCD2_ms", "gain_ms", "gain_pct",
                      "faster", "repeats", "bitwise_outputs")
            complete.append(dict(**p, **{k:r[k] for k in fields},
                                 raw=str(d.relative_to(root))))

    if len(complete) != N or len({p["q"] for p in complete}) != N:
        raise ValueError("Expected 100 distinct positive Q")

    tmp = root/"points.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(complete[0]))
        writer.writeheader()
        writer.writerows(sorted(complete, key=lambda p:p["q"]))
    tmp.replace(root/"points.csv")
    print("Saved", root/"points.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", type=Path)
    a = p.parse_args()
    if not 0 <= a.seed < 2**32:
        p.error("--seed must be in [0, 2**32)")
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/".data.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another data run is active in this directory")
        collect(root, a.seed, plan(root, a.seed, a.frames))
