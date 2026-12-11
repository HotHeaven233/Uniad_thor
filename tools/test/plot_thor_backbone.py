#!/usr/bin/env python3
"""Plot 100 single-camera ResNet+FPN shape medians and their all-point floor-linear fit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def matching_run(run, seed):
    """Use the seed and geometry stored by the collector, not a directory name."""
    try:
        manifest = json.loads((run / "manifest.json").read_text())
        complete = json.loads((run / "complete.json").read_text())
        areas = {s["w"] * s["h"] for s in manifest["shapes"]}
        return (manifest["seed"] == seed and len(manifest["shapes"]) == len(areas) == 100
                and complete["camera_rows"] == 6 * complete["measured_frames"]
                and complete["measured_frames"] >= 100 and (run / "raw.csv").is_file())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def locate_run(target, seed):
    if matching_run(target, seed):
        return target
    old = target.parent / "backbone_area_all"
    manifests = list(target.glob("measurements_*/manifest.json"))
    manifests.extend(old.glob(f"seeds20_*/seed_{seed}/manifest.json"))
    manifests.extend(old.glob("full_*/manifest.json"))
    for manifest in sorted(manifests, key=lambda p: p.stat().st_mtime, reverse=True):
        if matching_run(manifest.parent, seed):
            return manifest.parent
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, help="Integer between 0 and 4294967295")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    root = Path(__file__).resolve().parents[2]  # install at tools/test/plot_thor_backbone.py
    scripts = root / "tools/test/backbone_area"
    if not (scripts / "report.py").is_file():
        parser.exit(1, "Install thor_backbone_area_100.zip in the UniAD checkout first.\n")
    sys.path.insert(0, str(scripts))
    import report as area_report
    if not hasattr(area_report, "fit_floor_linear"):
        parser.exit(1, "Install the 100-shape version of thor_backbone_area_100.zip first.\n")

    target = root / "work_dirs" / f"Thor_Backbone_{args.seed}"
    target.mkdir(parents=True, exist_ok=True)
    run = locate_run(target, args.seed)
    if run is None:
        collect = scripts / "collect.py"
        config = os.environ.get("CONFIG", "projects/configs/stage2_e2e/base_e2e_tf32.py")
        checkpoint = os.environ.get("CHECKPOINT", "ckpts/uniad_base_e2e.pth")
        for file in (collect, root / config, root / checkpoint):
            if not file.is_file():
                parser.exit(1, f"Required file is missing: {file}\n")
        run = Path(tempfile.mkdtemp(prefix="measurements_", dir=target))
        print(f"Collecting 100 shapes in real UniAD forward: {run}", flush=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
        subprocess.run([sys.executable, str(collect), config, checkpoint, "--out", str(run),
                        "--seed", str(args.seed), "--shapes", "100", "--scenes", "3",
                        "--warmup", "2", "--repeats", "2", "--frames-per-scene", "1"],
                       cwd=root, env=env, check=True)
        if not matching_run(run, args.seed):
            raise RuntimeError(f"Collection did not produce a complete 100-shape run in {run}")
    else:
        print(f"Reusing measured data: {run}", flush=True)
    area_report.report(run, target, labels=True)
    (target / "data_source.txt").write_text(str(run) + "\n")
    print(f"Figure: {target / 'area_latency.png'}", flush=True)


if __name__ == "__main__":
    main()
