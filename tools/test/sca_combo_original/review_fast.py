import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def local_residual(q, y):
    # Estimate expected latency from the eight nearest other Q values.
    out = []
    for i in range(len(q)):
        near = np.argsort(abs(q-q[i]), kind="stable")[1:9]
        xx, yy = q[near], y[near]
        j, k = np.triu_indices(len(near), 1)
        slope = np.median((yy[j]-yy[k])/(xx[j]-xx[k]))
        expected = np.median(yy + slope*(q[i]-xx))
        out.append(y[i]-expected)
    return np.array(out)


def plot(root, q, a, b, idx):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#37639b", "#cc6428"]
    labels = ["Original", "Optimized (B+C+D2)"]
    pct = 100*(a-b)/a

    def limits(y, zero=False):
        lo, hi = np.percentile(y, [2, 98])
        if zero:
            lo, hi = min(lo, 0), max(hi, 0)
        pad = max((hi-lo)*.09, .5)
        return lo-pad, hi+pad

    # Identical latency limits for original and optimized, including separate figures.
    detail_y = limits(np.r_[a,b])
    span = max(float(np.ptp(np.r_[a,b])), 1.)
    full_y = (min(a.min(),b.min())-.05*span, max(a.max(),b.max())+.10*span)

    def panel(ax, series, ylim=None):
        for y, color, label in series:
            ax.scatter(q, y, color=color, s=17, lw=0, label=label)
            if ylim is not None:
                lo, hi = ylim
                for mask, bound, marker in [(y<lo,lo,"v"), (y>hi,hi,"^")]:
                    if mask.any():
                        ax.scatter(q[mask], np.full(mask.sum(),bound), c=color, s=42,
                                   marker=marker, clip_on=False, zorder=4)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlim(0,40000)
        ax.grid(axis="y",alpha=.22)
        ax.set_axisbelow(True)
        ax.set_xlabel("Active BEV queries")

    variants = [
        ("original", [(a,colors[0],labels[0])]),
        ("optimized", [(b,colors[1],labels[1])]),
        ("comparison", [(a,colors[0],labels[0]), (b,colors[1],labels[1])]),
    ]
    for name, series in variants:
        both = name == "comparison"
        fig = plt.figure(figsize=(10,6.4 if both else 3.65), constrained_layout=True)
        grid = fig.add_gridspec(2 if both else 1, 2, width_ratios=(2.2,1))
        zoom = fig.add_subplot(grid[0,0])
        full = fig.add_subplot(grid[0,1])
        panel(zoom, series, detail_y)
        panel(full, series)
        full.set_ylim(*full_y)
        zoom.set(title="Latency detail", ylabel="Encoder wrapper latency (ms)")
        full.set_title("Full range")
        zoom.legend(frameon=False)

        if name != "original":
            full.scatter(q[idx], b[idx], s=72, facecolor="none", edgecolor="black")
            right = q[idx] > 20000
            full.annotate(f"Q={q[idx]}\n{b[idx]:.1f} ms", (q[idx],b[idx]),
                          xytext=(-5 if right else 5,-5), textcoords="offset points",
                          va="top", ha="right" if right else "left", fontsize=8)

        if both:
            gain = fig.add_subplot(grid[1,0])
            allgain = fig.add_subplot(grid[1,1])
            for ax, bounds in [(gain,limits(pct,True)), (allgain,None)]:
                panel(ax, [(pct,"#24745f","Saving")], bounds)
                ax.axhline(0,color=".35",lw=.8)
            gain.set(title="Paired latency reduction", ylabel="Reduction vs. original (%)")
            allgain.set_title("Full range")

        for ext in ("png","pdf"):
            fig.savefig(root/f"encoder_{name}_detail.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)


def retest(root, rows, chosen):
    r = rows[chosen]
    others = [j for j,s in enumerate(rows) if j != chosen and s["token"] == r["token"]]
    sample = [chosen]
    if others:
        sample.append(min(others, key=lambda j:abs(int(rows[j]["q"])-int(r["q"]))))

    masks = []
    for j in sample:
        row = rows[j]
        path = Path(row["mask"])
        ids = np.load(path, allow_pickle=False)
        if (path.stem != row["token"] or ids.shape != (int(row["q"]),)
                or hashlib.sha256(ids.tobytes()).hexdigest() != row["ids_sha256"]):
            raise ValueError(f"Mask mismatch: {path}")
        masks.append(str(path))

    dest = Path(tempfile.mkdtemp(prefix="outlier_retest_",dir=root))/"data"
    worker = Path(__file__).resolve().with_name("bench_combo.py")
    seed = json.loads((root/"fast_run.json").read_text())["seed"]
    subprocess.run([sys.executable,"-u",str(worker),"--mask",*masks,
                    "--seed",str(seed),"--out",str(dest)], check=True)

    print("\nQ     fast_BCD2   repeat_BCD2[min/median/max]   paired_gain   faster")
    for i,j in enumerate(sample):
        row = rows[j]
        path = dest/f"{i:02d}_Q{row['q']}_{row['token']}"/"timings.csv"
        raw = read(path)
        t = {(int(x["repeat"]),x["arm"]):float(x["wrapper_ms"]) for x in raw}
        b = np.array([t[k,"BCD2"] for k in range(1,9)])
        a = np.array([t[k,"A"] for k in range(1,9)])
        print(f"{row['q']:>5}  {float(row['BCD2_ms']):9.2f}   "
              f"{b.min():.2f}/{np.median(b):.2f}/{b.max():.2f}            "
              f"{np.median(a-b):+.2f} ms     {(a>b).sum()}/8")
    print("Retest:",dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["plot","retest"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--q", type=int, help="Select a particular measured Q")
    args = p.parse_args()

    root = args.out.resolve()
    rows = sorted(read(root/"points.csv"), key=lambda r:int(r["q"]))
    q = np.array([int(r["q"]) for r in rows])
    if len(set(q)) != 100 or len(q) != 100:
        p.error("Expected all 100 distinct Q values")
    a, b = [np.array([float(r[k]) for r in rows]) for k in ("A_ms","BCD2_ms")]
    resid = local_residual(q,b)
    if args.q is not None and args.q not in q:
        p.error("--q must be one of the measured Q values")
    idx = int(np.argmax(resid) if args.q is None else np.flatnonzero(q == args.q)[0])

    # Include local spikes, largest paired regression and raw maximum.
    show = dict.fromkeys([idx, *np.argsort(-resid)[:3], np.argmax(b-a), np.argmax(b)])
    print("Q      frame      A_wrap   B_wrap    gain    B_local_excess   A_core   B_core   first")
    for i in show:
        r = rows[i]
        print(f"{q[i]:5d}  {r['token'][:8]} {a[i]:8.2f} {b[i]:8.2f} {a[i]-b[i]:+7.2f}"
              f" {resid[i]:+14.2f} {float(r['A_core_ms']):8.2f}"
              f" {float(r['BCD2_core_ms']):8.2f}   {r['first']}")
    print(f"Selected Q={q[idx]}", flush=True)

    if args.mode == "plot":
        plot(root,q,a,b,idx)
        print("Plots:",root)
    else:
        retest(root,rows,idx)
