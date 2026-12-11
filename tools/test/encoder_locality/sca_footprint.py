import argparse
import csv
import importlib
import os
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np


def footprint(loc, h, w):
    # One camera and one FPN level. Shape: valid queries, heads, points, xy.
    heads = loc.shape[1]
    area = h * w
    union = np.zeros(area, dtype=bool)
    used = reads = query_pixels = group_pixels = 0

    for head in range(heads):
        xy = loc[:, head] * np.array([w, h], np.float32) - np.float32(0.5)
        if not np.isfinite(xy).all():
            raise ValueError("Nonfinite sampling location")
        x, y = xy[..., 0], xy[..., 1]
        inside = (x > -1) & (x < w) & (y > -1) & (y < h)
        q, pt = np.nonzero(inside)
        x, y = x[q, pt], y[q, pt]
        ix = np.floor(x).astype(np.int64)
        iy = np.floor(y).astype(np.int64)

        keys = []
        for dx in (0, 1):
            for dy in (0, 1):
                xx, yy = ix + dx, iy + dy
                ok = ((xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
                      & (np.abs(x - xx) < 1) & (np.abs(y - yy) < 1))
                keys.append(q[ok] * area + yy[ok] * w + xx[ok])

        keys = np.concatenate(keys)
        reads += keys.size
        qp = np.unique(keys)                  # distinct (query, pixel)
        query_pixels += qp.size
        px = qp % area
        touched = np.unique(px)
        union[touched] = True
        used += touched.size
        group = (qp // area) // 32            # consecutive camera-packed queries
        group_pixels += np.unique(group * area + px).size

    return dict(area=area, capacity=heads * area, pixels=int(union.sum()),
                used=used, reads=reads, query_pixels=query_pixels,
                group_pixels=group_pixels)


def capture(model, forward):
    scas = [layer.attentions[1]
            for layer in model.pts_bbox_head.transformer.encoder.layers]
    rows, seen = [], []

    def bind(sca, lid):
        native = sca.forward
        scope = importlib.import_module(type(sca.deformable_attention).__module__)
        op = scope.MultiScaleDeformableAttnFunction_fp32

        def run(*args, **kw):
            mask = kw["bev_mask"]
            if mask.ndim != 4 or mask.shape[1] != 1:
                raise ValueError("Expected bev_mask [camera,1,Q,anchors]")
            counts = mask.any(-1)[:, 0].sum(-1).cpu().tolist()

            def sample(v, shape, start, loc, weights, stride):
                if tuple(loc.shape[:2]) != (len(counts), max(counts)):
                    raise ValueError(f"Packed shape {loc.shape}, visible {counts}")
                result = op.apply(v, shape, start, loc, weights, stride)
                coords = loc.detach().float().cpu().numpy()
                for level, (h, w) in enumerate(shape.tolist()):
                    for cam, n in enumerate(counts):
                        stats = footprint(coords[cam, :n, :, level], h, w)
                        rows.append(dict(layer=lid, camera=cam, level=level,
                                         h=h, w=w, visible=n, **stats))
                seen.append(lid)
                return result

            tap = type("Tap", (), {"apply": staticmethod(sample)})
            with patch.object(scope, "MultiScaleDeformableAttnFunction_fp32", tap):
                return native(*args, **kw)
        return run

    with ExitStack() as stack:
        for lid, sca in enumerate(scas):
            stack.enter_context(patch.object(sca, "forward", bind(sca, lid)))
        _, token = forward()
    if seen != list(range(len(scas))):
        raise RuntimeError(f"Unexpected SCA calls {seen}")
    return token, rows


def collect(a):
    from generate_data import configure
    from warp_ab import Warp
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "encoder_cost"))
    import hooks

    native_install = hooks.install

    def attach(model, ae, warp):
        shared = Warp(warp)
        state = native_install(model, ae, shared)
        state["shared"] = shared
        return state

    if a.out.exists():
        raise FileExistsError(a.out)
    if not (0 <= a.seed < 2**32 and a.frames > 0
            and all(0 < q < 40000 for q in a.q)):
        raise ValueError("Expected a uint32 seed, positive frame count and 0<Q<40000")

    with patch.object(hooks, "install", attach):
        w, ds, pairs, model, state, net, _ = configure()

    infos = ds.data_infos
    jobs = []
    if a.masks:
        scenes = defaultdict(list)
        for i, info in enumerate(infos):
            scenes[str(info["scene_token"])].append(i)
        for scene, idx in scenes.items():
            idx.sort(key=lambda i: infos[i]["timestamp"])
            for prev, cur in zip(idx, idx[1:]):
                file = a.masks / (str(infos[cur]["token"]) + ".npy")
                if not file.is_file():
                    continue
                raw = np.load(file, allow_pickle=False)
                if raw.ndim != 1 or raw.dtype.kind not in "iu":
                    raise ValueError(file)
                ids = np.sort(raw.astype(np.int64))
                if not len(ids):
                    continue
                if ids[0] < 0 or ids[-1] >= 40000 or len(np.unique(ids)) != len(ids):
                    raise ValueError(file)
                if len(ids) < 40000:
                    jobs.append((scene, prev, cur, len(ids), ids))
        if not jobs:
            raise ValueError("No selective scheduler masks matched Thor sample tokens")
        rng = np.random.default_rng(a.seed)
        jobs = [jobs[i] for i in rng.permutation(len(jobs))[:a.frames]]
    else:
        for p in pairs[:a.frames]:
            jobs.extend((p["scene"], p["previous"], p["measured"], q, None)
                        for q in a.q)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".partial.csv")
    writer = None
    with tmp.open("x", newline="") as f:
        for scene, prev, cur, q, scheduled in jobs:
            token = str(infos[cur]["token"])
            arms = [("random", w.query_ids(a.seed, cur, q))]
            if scheduled is not None:
                arms.append(("scheduler", scheduled))

            for policy, ids in arms:
                w.base._reset_temporal_state(model)
                state.update(mode="warm", variant="row6", check=False, indices=None,
                             cache=None, pose=None, projection=None, output=None)
                w.forward(net, ds, prev, scene, w.PAIR_SEED + prev, state)
                state["shared"].start("shared6")
                state.update(mode="measure", indices=ids)
                got, rows = capture(
                    model, lambda: w.forward(net, ds, cur, scene, w.PAIR_SEED + cur, state)
                )
                if got != token:
                    raise ValueError(f"Dataset token mismatch {got} vs {token}")
                for r in rows:
                    row = dict(scene=scene, token=token, frame=cur, q=q,
                               policy=policy, seed=a.seed, **r)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
                print(f"frame={cur} Q={q} {policy} complete", flush=True)
    os.replace(tmp, a.out)
    print(a.out.resolve())


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = ["area", "capacity", "pixels", "used", "reads", "query_pixels", "group_pixels"]
    groups = defaultdict(lambda: np.zeros(len(keys), dtype=np.int64))
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            groups[r["token"], int(r["q"]), r["policy"]] += [int(r[k]) for k in keys]
    if not groups:
        raise ValueError("Empty CSV")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    table = path.with_name(path.stem + "_summary.csv")
    with table.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["token", "q", "policy", "pixel_pct", "pixel_head_pct",
                         "reads_per_used", "queries_per_used", "within32_query_reuse_pct"])
        for (token, q, policy), counts in sorted(groups.items()):
            area, cap, pix, u, r, d, b = counts
            vals = [100*pix/area, 100*u/cap, r/u if u else np.nan,
                    d/u if u else np.nan, 100*(d-b)/d if d else np.nan]
            writer.writerow([token, q, policy, *vals])
            print(f"{policy:9s} Q={q:5d} {token[:8]}  pixel={vals[0]:.1f}%  "
                  f"head={vals[1]:.1f}%  reads={vals[2]:.2f}  "
                  f"queries={vals[3]:.2f}  local32={vals[4]:.1f}%")
            for ax, value in zip(axes, [vals[1], vals[3], vals[4]]):
                ax.scatter(q, value, label=policy,
                           marker="o" if policy == "random" else "x",
                           color="C0" if policy == "random" else "C1")
    for ax, title in zip(axes, ["Pixel-head coverage (%)",
                                "Distinct queries / used pixel-head",
                                "Within-32 cross-query reuse (%)"]):
        ax.set(xlabel="Active queries", ylabel=title, xscale="log")
        ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    legend = dict(zip(labels, handles))
    axes[0].legend(legend.values(), legend.keys())
    fig.tight_layout()
    image = path.with_name(path.stem + "_footprint.png")
    fig.savefig(image, dpi=180)
    plt.close(fig)
    print(table.resolve(), image.resolve(), sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--seed", type=int, default=3260233994)
    d.add_argument("--q", type=int, nargs="+", default=[256, 4096, 16384])
    d.add_argument("--frames", type=int, default=3)
    d.add_argument("--masks", type=Path)
    sub.add_parser("plot").add_argument("csv", type=Path)
    sub.add_parser("check")
    a = p.parse_args()
    if a.cmd == "data":
        collect(a)
    elif a.cmd == "plot":
        plot(a.csv)
    else:
        xy = np.full((33, 2, 2, 2), .25, dtype=np.float32)
        xy[:, 1, :, 0] = .75
        z = footprint(xy, 2, 2)
        assert [z[k] for k in ("pixels", "used", "reads", "query_pixels",
                                "group_pixels")] == [2, 2, 132, 66, 4]
        assert footprint(xy[:0], 2, 2)["used"] == 0
        xy.fill(0)
        assert footprint(xy[:1], 2, 2)["reads"] == 4
        print("PASS")
