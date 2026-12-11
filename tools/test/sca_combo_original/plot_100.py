import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def plot(root, pdf):
    with (root/"points.csv").open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r:int(r["q"]))

    def values(key):
        return np.array([float(r[key]) for r in rows])

    q, a, b, gain = map(values, ("q", "A_ms", "BCD2_ms", "gain_ms"))
    if (len(q) != 100 or len(set(q)) != 100 or min(q) <= 0
            or not np.isfinite([q, a, b, gain]).all()):
        raise ValueError("Expected 100 complete finite points")

    colors = ("#37639B", "#D26629")
    labels = ("Original encoder", "Optimized encoder (B+C+D2)")
    pad = max(1., (max(a.max(), b.max()) - min(a.min(), b.min())) * .06)
    ylim = (min(a.min(), b.min()) - pad, max(a.max(), b.max()) + pad)

    def style(ax):
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(7, integer=True))
        ax.set_xlim(0, 40000)

    def save(fig, stem):
        fig.savefig(root/(stem+".png"), dpi=210, bbox_inches="tight")
        if pdf:
            fig.savefig(root/(stem+".pdf"), bbox_inches="tight")
        plt.close(fig)

    for y, label, color, stem in zip(
            (a, b), labels, colors, ("encoder_original", "encoder_optimized")):
        fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
        ax.scatter(q, y, s=21, color=color, alpha=.83, linewidths=0)
        ax.set(title=label, xlabel="Active BEV queries (Q)",
               ylabel="Encoder wrapper latency (ms)", ylim=ylim)
        style(ax)
        save(fig, stem)

    fig, (ax, delta) = plt.subplots(
        2, 1, sharex=True, figsize=(7.5, 6.0),
        gridspec_kw={"height_ratios": [2.2, 1]}, constrained_layout=True)

    # Each vertical segment connects the same frame, query set and Q.
    ax.vlines(q, np.minimum(a, b), np.maximum(a, b), color=".79", lw=.8)
    for y, label, color in zip((a, b), labels, colors):
        ax.scatter(q, y, s=16, label=label, color=color, alpha=.86, linewidths=0)
    ax.set(ylabel="Encoder wrapper latency (ms)", ylim=ylim)
    ax.legend(frameon=False)

    delta.axhline(0, color=".35", lw=.9)
    delta.scatter(q, gain, s=17, color="#257660", alpha=.88, linewidths=0)
    delta.set(xlabel="Active BEV queries (Q)", ylabel="Paired saving (ms)")
    for axis in (ax, delta):
        style(axis)
    save(fig, "encoder_comparison")

    print("Plots:", root)
    print(f"Positive paired median: {(gain > 0).sum()}/100 points")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pdf", action="store_true")
    args = p.parse_args()
    plot(args.out.resolve(), args.pdf)
