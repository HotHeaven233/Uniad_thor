import ast
import runpy
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import maximum_filter

import experiment
from backbone import Slot, cnn, packed_input, sync_ms
from geometry import Tile, key
from tight_one import Single, boxes, scatter


def make_plan(cells, H, W):
    grid = np.zeros((H // 32, W // 32), dtype=bool)
    grid.flat[list(cells)] = True
    # B: 32 px guard around the active fine-grid cells.
    points = np.argwhere(maximum_filter(grid, size=3, mode="constant", cval=0))

    def tile(p):
        bounds = (*p.min(0), *(p.max(0) + 1))
        # Guard is already in points. boxes() applies B's 32 px halo and alignment.
        return Tile(*boxes(bounds, H, W, 0))

    one = (tile(points),)
    best = None
    for axis in (0, 1):
        for cut in np.unique(points[:, axis])[1:]:
            left = points[:, axis] < cut
            group = (tile(points[left]), tile(points[~left]))
            rank = (int(np.prod(key(group))), tuple(t.source for t in group))
            if best is None or rank < best[0]:
                best = (rank, group)
    return one, best[1] if best else ()


class Probe(Single):
    @torch.no_grad()
    def prepare(self, model, meta, img):
        first = self.engine is None
        super().prepare(model, meta, img)
        if not first:
            return

        from projects.mmdet3d_plugin.utils.bev_scheduler_offline import (
            build_patch_dependency_table,
        )

        while isinstance(img, (tuple, list)):
            img = img[0]
        d = Path(self.opt.g03_dir)
        rows = pd.read_csv(d / "by_camera.csv", dtype={"token": str})
        rows = rows[(rows.stage == "G3") & (rows.guard == 32) & (rows.halo == 32)]
        frames = pd.read_csv(self.opt.lock / "data/frames.csv").set_index("token")
        self.plans, self.samples, self.seen = {}, [], set()
        self.graphs, self.buf = {}, None

        for scene, part in rows.groupby(rows.token.map(frames.scene_token)):
            with np.load(d / f"calib_{scene}.npz") as cal:
                H, W = map(int, cal["hw"])
                table = build_patch_dependency_table(
                    model.pc_range, cal["lidar2img"], (H, W),
                    model.bev_h, model.bev_w,
                    model.pts_bbox_head.transformer.encoder.num_points_in_pillar,
                    H // 32, W // 32, 0,
                )
            for token, cameras in part.groupby("token"):
                ids = self.lock[token + "_S"]
                for r in cameras.itertuples():
                    cells = set()
                    for q in ids:
                        cells.update(table[int(q)].get(r.cam, ()))
                    one, two = make_plan(cells, H, W)
                    saved_one = tuple(ast.literal_eval(r.single_box))
                    saved_two = tuple(map(tuple, ast.literal_eval(r.batch_boxes)))
                    if one[0].source != saved_one or tuple(t.source for t in two) != saved_two:
                        raise ValueError(f"G3 box mismatch: {token} camera {r.cam}")
                    self.plans[token, r.cam] = (one, two)
            del table

        assert len(self.plans) == len(rows) == 37
        assert set(self.plans) == set(self.expected)

        # Offline stage. Only shapes actually used by the two candidates enter capture.
        freq = Counter(key(g) for pair in self.plans.values() for g in pair if g)
        for k in sorted(freq):
            if np.prod(k) < self.opt.knee:
                n, h, w = k
                sample = img[:, 0, :, :h, :w].expand(n, -1, -1, -1).contiguous()
                self.graphs[k] = Slot(model, sample)

        torch.cuda.synchronize()
        manifest = [
            dict(n=k[0], h=k[1], w=k[2], calls=v, captured=k in self.graphs)
            for k, v in sorted(freq.items())
        ]
        pd.DataFrame(manifest).to_csv(self.opt.out / "capture.csv", index=False)
        (self.opt.out / "CAPTURE_READY").touch()
        print("CAPTURE_READY", len(self.graphs), "shapes", flush=True)
        while not (self.opt.out / "MEASURE").exists():
            time.sleep(1)

    def route(self, img, cam, old, group, slot):
        camera = img[:, cam]
        if self.model.use_grid_mask:
            camera = self.model.grid_mask(camera)

        if slot is None:
            fs = cnn(self.model, packed_input(camera, group))
        else:
            # Copy current ROI pixels into the captured static input.
            packed_input(camera, group, slot.x)
            slot.g.replay()
            fs = slot.out

        for i, t in enumerate(group):
            feat = fs if len(group) == 1 else [f[i:i+1] for f in fs]
            scatter(self.buf, 0, feat, self.model._backbone_feat_meta,
                    old, t.core, t.source)

    @torch.no_grad()
    def execute(self, img, canvas, cam, old, core, src, slot=None):
        k = (self.token, cam)
        if k in self.plans:
            assert k not in self.seen
            self.seen.add(k)
            one, two = self.plans[k]
            assert (core, src) == tuple(one[0])

            # Scratch destination has the same feature dimensions as one real camera.
            if self.buf is None:
                self.buf = [torch.empty_like(f[:, :1]) for f in canvas]

            jobs = []
            for name, group in (("one", one), ("two", two)):
                if group:
                    jobs.append((name, group, None))
                    if key(group) in self.graphs:
                        jobs.append((name, group, self.graphs[key(group)]))

            for name, g, engine in jobs:
                self.route(img, cam, old, g, engine)
            torch.cuda.synchronize()

            for rep in range(self.opt.pairs):
                # Adjacent rounds reverse order to balance first/last effects.
                i = (rep // 2) % len(jobs)
                order = jobs[i:] + jobs[:i]
                for name, g, engine in (order[::-1] if rep % 2 else order):
                    ms = sync_ms(lambda: self.route(img, cam, old, g, engine))
                    n, h, w = key(g)
                    self.samples.append(dict(
                        token=self.token, cam=cam, rep=rep, route=name,
                        graph=int(engine is not None), n=n, h=h, w=w,
                        pixels=n*h*w, ms=ms,
                    ))
            print(f"camera {len(self.seen)}/{len(self.plans)} "
                  f"{self.token[:8]} cam={cam}", flush=True)

        # Only B's original output advances the temporal state.
        super().execute(img, canvas, cam, old, core, src, slot)

    def finish(self):
        assert self.seen == set(self.plans)
        pd.DataFrame(self.samples).to_csv(self.opt.out / "raw.csv", index=False)
        super().finish()


def report(out):
    d = pd.read_csv(out / "raw.csv")
    compare = []
    for (token, cam), block in d.groupby(["token", "cam"]):
        arms = {r: a for r, a in block.groupby("route")}
        if "two" not in arms:
            continue
        for policy in ("eager", "below_knee_graph"):
            pair = {}
            rec = dict(token=token, cam=cam, policy=policy)
            for route, a in arms.items():
                g = int(policy != "eager" and a.graph.max() == 1)
                v = a[a.graph == g].set_index("rep").sort_index()
                pair[route] = v.ms
                rec.update({
                    route+"_graph": g,
                    route+"_px": int(v.pixels.iloc[0]),
                    route+"_ms": v.ms.median(),
                })
            assert pair["one"].index.equals(pair["two"].index)
            gain = pair["one"] - pair["two"]
            rec.update(area_ratio=rec["two_px"]/rec["one_px"],
                       gain_ms=gain.median(), wins=int((gain > 0).sum()),
                       pairs=len(gain))
            compare.append(rec)

    t = pd.DataFrame(compare)
    if t.empty:
        print("没有可切分的双框，详见 raw.csv")
        return
    t.to_csv(out / "by_camera.csv", index=False)
    for policy, p in t.groupby("policy"):
        print(f"\n{policy}: 双框更快 {(p.gain_ms > 0).sum()}/{len(p)} 次相机调用")
        bins = pd.cut(p.area_ratio, [0, .8, .9, 1, 1.1, float("inf")])
        print(p.groupby(bins, observed=True).gain_ms.agg(
            calls="size", two_wins=lambda x: (x > 0).sum(),
            paired_gain_ms="median").round(3))
    print(out / "by_camera.csv")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(Path(sys.argv[2]))
    else:
        experiment.Experiment = Probe
        runpy.run_path(str(Path(__file__).with_name("worker.py")), run_name="__main__")
