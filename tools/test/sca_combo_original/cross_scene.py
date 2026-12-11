import argparse
import csv
import hashlib
import json
import pickle
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

BUDGETS = (196, 450, 700)
PILOT = (
    "61f89208546a4045af336659ebe8db05",
    "08e76760a8c64a92a86686baf68f6aff",
)
SCRIPT = Path(__file__).resolve()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def inventory(meta):
    by_budget = {}
    for b in BUDGETS:
        found = {}
        root = Path(f"work_dirs/Thor_SCA_RealMasks_b{b}")
        for run in sorted(root.glob("*"), reverse=True):
            if (run/"latency.csv").is_file():
                for path in (run/"masks").glob("*.npy"):
                    if path.stem in meta:
                        found.setdefault(path.stem, path.resolve())
        by_budget[b] = found

    common = set.intersection(*(set(v) for v in by_budget.values()))
    groups = defaultdict(list)
    for token in common:
        groups[meta[token][0]].append(token)
    return by_budget, {scene: tokens for scene, tokens in groups.items()
                       if len(tokens) >= 2}


def plan(args):
    with open("data/infos/nuscenes_infos_temporal_val.pkl", "rb") as f:
        infos = pickle.load(f)["infos"]
    meta = {str(x["token"]): (str(x["scene_token"]), x["timestamp"]) for x in infos}
    excluded = {meta[t][0] for t in PILOT} | {"9f1f69646d644e35be4fe0122a8b91ef"}
    first = {}
    for scene, stamp in meta.values():
        first[scene] = min(stamp, first.get(scene, stamp))
    meta = {k: v for k, v in meta.items() if v[0] not in excluded and v[1] > first[v[0]]}
    del infos

    paths, groups = inventory(meta)
    print(f"已有三个 budget 共同覆盖的新场景：{len(groups)}", flush=True)
    if len(groups) < args.scenes and args.export_frames:
        exporter = Path("tools/test/encoder_locality/run_qcbev_checked.sh").resolve()
        if not exporter.is_file():
            raise FileNotFoundError(exporter)
        for b in BUDGETS:
            print(f"导出真实 mask：budget={b}, frames={args.export_frames}", flush=True)
            subprocess.run(["bash", str(exporter), str(args.export_frames), str(b)], check=True)
            paths, groups = inventory(meta)
            if len(groups) >= args.scenes:
                break

    if len(groups) < args.scenes:
        raise SystemExit(
            f"符合条件的新场景只有 {len(groups)} 个，目标 {args.scenes} 个。"
            "可提高 --export-frames 后重跑，或显式调小 --scenes。")

    rng = random.Random(args.seed)
    selected = []
    for scene in rng.sample(sorted(groups), args.scenes):
        tokens = sorted(groups[scene], key=lambda t: (meta[t][1], t))
        half = len(tokens)//2
        for token in (rng.choice(tokens[:half]), rng.choice(tokens[half:])):
            for b in BUDGETS:
                path = paths[b][token]
                ids = np.load(path, allow_pickle=False)
                if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < len(ids) < 40000
                        or ids.min() < 0 or ids.max() >= 40000 or len(np.unique(ids)) != len(ids)):
                    raise ValueError(f"Invalid mask: {path}")
                selected.append(dict(scene=scene, token=token, budget=b, q=len(ids),
                    path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return selected


def worker(rows, job, seed):
    import bench_combo as combo
    original = combo.w.forward
    seen, geom = set(), []

    def forward(net, ds, i, scene, data_seed, state):
        ids = state["indices"]
        # bench_combo's first measured-mode call for each mask is A validation.
        capture = state["mode"] == "measure" and id(ids) not in seen
        handle = nullcontext()
        if capture:
            def grab(mod, args, kw):
                n = kw["bev_mask"][:, 0].any(-1).sum(1).tolist()
                if len(n) != 6 or kw["bev_mask"].size(2) != len(ids):
                    raise RuntimeError("Unexpected camera layout")
                geom.append(dict(token=str(ds.data_infos[i]["token"]), q=len(ids),
                                 counts=n, e=sum(n), m=max(n)))

            sca = net.module.pts_bbox_head.transformer.encoder.layers[0].attentions[1]
            handle = sca.register_forward_pre_hook(grab, with_kwargs=True)
        with handle:
            result = original(net, ds, i, scene, data_seed, state)
        if capture:
            seen.add(id(ids))
        return result

    for r in rows:
        if hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("Mask changed: " + r["path"])

    with patch.object(combo.w, "forward", forward):
        combo.main(SimpleNamespace(mask=[Path(r["path"]) for r in rows],
                                   out=job/"data", seed=seed, strict_bits=False))

    if [(r["token"], r["q"]) for r in rows] != [(g["token"], g["q"]) for g in geom]:
        raise RuntimeError("Geometry does not match manifest")
    write_csv(job/"geometry.csv", geom)
    (job/"DONE").write_text("ok\n")


def completed(root, scene):
    return sorted((root/scene).glob("trial_*/DONE"))


def report(root, rows):
    frames, scenes = [], []
    for scene in dict.fromkeys(r["scene"] for r in rows):
        marks = completed(root, scene)
        if not marks:
            raise SystemExit("Incomplete scene: " + scene)
        job = marks[-1].parent
        geo = read_csv(job/"geometry.csv")
        group = [r for r in rows if r["scene"] == scene]

        for i, r in enumerate(group):
            d = job/"data"/f"{i:02d}_Q{r['q']}_{r['token']}"
            if json.loads((d/"input.json").read_text())["scene"] != scene:
                raise ValueError(d)
            raw = read_csv(d/"timings.csv")
            x = {(int(t["repeat"]), t["arm"]): float(t["wrapper_ms"]) for t in raw}
            if len(raw) != 16 or len(x) != 16:
                raise ValueError(f"Incomplete paired timing: {d}")

            a = [x[k, "A"] for k in range(1, 9)]
            b = [x[k, "BCD2"] for k in range(1, 9)]
            gain = [u-v for u, v in zip(a, b)]
            checks = read_csv(d/"validation.csv")
            if len(checks) != 13 or any(int(t["outside_tol"]) for t in checks):
                raise ValueError(f"Incomplete numerical validation: {d}")

            frames.append(dict(
                scene=scene, token=r["token"], budget=r["budget"], q=r["q"],
                m=int(geo[i]["m"]), e=int(geo[i]["e"]), A_ms=median(a), BCD2_ms=median(b),
                gain_ms=median(gain), gain_pct=median(100*z/u for z, u in zip(gain, a)),
                faster=sum(z > 0 for z in gain),
                bitwise=sum(int(t["bit_mismatches"]) == 0 for t in checks)))

        local = [f for f in frames if f["scene"] == scene]
        scenes.append(dict(scene=scene, conditions=len(local),
            gain_ms=median(f["gain_ms"] for f in local),
            gain_pct=median(f["gain_pct"] for f in local),
            positive_conditions=sum(f["gain_ms"] > 0 for f in local)))

    write_csv(root/"by_frame.csv", frames)
    write_csv(root/"by_scene.csv", scenes)
    print("\nscene       wrapper配对收益   配对降幅   正收益条件数")
    for s in scenes:
        print(f"{s['scene'][:8]}    {s['gain_ms']:+7.3f} ms   {s['gain_pct']:+6.2f}%"
              f"       {s['positive_conditions']}/{s['conditions']}")
    print(f"场景等权中位降幅：{median(s['gain_pct'] for s in scenes):+.2f}%")
    print(f"正收益场景：{sum(s['gain_ms'] > 0 for s in scenes)}/{len(scenes)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "worker", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3260233994)
    p.add_argument("--scenes", type=int, default=6)
    p.add_argument("--export-frames", type=int, default=0)
    p.add_argument("--scene")
    p.add_argument("--job", type=Path)
    args = p.parse_args()

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    locked = root/"manifest.json"
    if not locked.exists():
        if args.mode != "run" or args.scenes < 1:
            p.error("A run with at least one scene is required")
        items = plan(args)
        tmp = locked.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(seed=args.seed, rows=items), indent=2))
        tmp.replace(locked)

    manifest = json.loads(locked.read_text())
    rows, seed = manifest["rows"], manifest["seed"]
    if args.mode == "worker":
        worker([r for r in rows if r["scene"] == args.scene], args.job, seed)
    else:
        if args.mode == "run":
            for scene in dict.fromkeys(r["scene"] for r in rows):
                if completed(root, scene):
                    continue
                folder = root/scene
                folder.mkdir(exist_ok=True)
                job = tempfile.mkdtemp(prefix="trial_", dir=folder)
                print("Benchmark scene", scene, "→", job, flush=True)
                subprocess.run([sys.executable, str(SCRIPT), "worker", "--out", str(root),
                                "--scene", scene, "--job", job], check=True)
        report(root, rows)
