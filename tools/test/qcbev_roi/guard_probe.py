import ast
import importlib
import json
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import maximum_filter

import experiment
from backbone import cnn, FPN
from geometry import Tile, slices
from g03_geometry import footprint, raster


def tight(points):
    lo = points.min(0)*32
    hi = (points.max(0)+1)*32
    return tuple(map(int, (*lo, *hi)))


def expand(box, halo, anchor, limits):
    lo = [max(limits[i], anchor[i]+(box[i]-halo-anchor[i])//64*64)
          for i in (0, 1)]
    hi = [min(limits[i+2], anchor[i]-(-(box[i+2]+halo-anchor[i])//64)*64)
          for i in (0, 1)]
    return tuple(lo+hi)


def plans(grid, guard, shape):
    protected = maximum_filter(grid, size=2*(guard//32)+1,
                               mode="constant", cval=0)
    points = np.argwhere(protected)
    yield "one", [tight(points)], None
    best = None
    for axis in (0, 1):
        for k in np.unique(points[:, axis])[1:]:
            left = points[:, axis] < k
            cores = [tight(points[left]), tight(points[~left])]
            boxes = tuple(expand(b, 32, (0, 0), (0, 0, *shape)) for b in cores)
            area = sum((r-y)*(c-x) for y, x, r, c in boxes)
            candidate = (area, boxes, axis, int(k)*32, cores)
            if best is None or candidate < best:
                best = candidate
    if best is not None:
        yield "two", best[-1], (best[2], best[3])


def hits(xy, h, w):
    # align_corners=False 对应的双线性邻点，保留重复读取次数。
    xy = xy*np.array([w, h], np.float32)-np.float32(.5)
    if not np.isfinite(xy).all():
        raise ValueError("nonfinite SCA sampling location")
    x, y = xy[..., 0].ravel(), xy[..., 1].ravel()
    valid = (x > -1) & (x < w) & (y > -1) & (y < h)
    x, y = x[valid], y[valid]
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    hist = np.zeros(h*w, dtype=np.int64)
    for dx in (0, 1):
        for dy in (0, 1):
            xx, yy = ix+dx, iy+dy
            ok = ((xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
                  & (abs(x-xx) < 1) & (abs(y-yy) < 1))
            hist += np.bincount(yy[ok]*w+xx[ok], minlength=h*w)
    return hist.reshape(h, w)


def tap(sca, lid, probe):
    native = sca.forward
    mod = importlib.import_module(type(sca.deformable_attention).__module__)
    op = mod.MultiScaleDeformableAttnFunction_fp32

    def run(*args, **kw):
        if probe.data is None:
            return native(*args, **kw)
        counts = kw["bev_mask"].any(-1)[:, 0].sum(-1).tolist()

        def sample(v, shape, start, loc, weight, step):
            result = op.apply(v, shape, start, loc, weight, step)
            if tuple(loc.shape[:2]) != (6, max(counts)) or lid in probe.seen:
                raise ValueError(f"unexpected SCA calls or packed layout at layer {lid}")
            probe.seen.add(lid)
            levels = shape.tolist()
            for cam, n in enumerate(counts):
                for l, (h, w) in enumerate(levels):
                    xy = loc[cam, :n, :, l].detach().float().cpu().numpy()
                    probe.hist[lid, cam, l] = hits(xy, h, w)
            return result

        proxy = type("SamplerTap", (), {"apply": staticmethod(sample)})
        with patch.object(mod, "MultiScaleDeformableAttnFunction_fp32", proxy):
            return native(*args, **kw)
    return run


class Probe(experiment.Experiment):
    def __init__(self, opt):
        super().__init__(opt)
        self.data = None
        self.completed = set()
        self.tables = {}
        self.details = []
        self.native_rows = []
        self.geom = Path(os.environ["GEOM"])
        self.boxes = pd.read_csv(self.geom/"by_camera.csv")
        self.frames = pd.read_csv(opt.lock/"data/frames.csv").set_index("token")
        self.target = set(self.boxes.token)
        self.attached = False

    def prepare(self, model, meta, img):
        self.flush()
        super().prepare(model, meta, img)
        if self.attached:
            return
        self.attached = True
        self.seen = set()
        self.hist = {}
        native = model.extract_img_feat_selective

        def extract(img, activated_patches, n_patch_h, n_patch_w, backbone_stride=32):
            prev = model.prev_img_feats
            result = native(img, activated_patches, n_patch_h, n_patch_w, backbone_stride)
            if self.token in self.target:
                if self.data is not None or prev is None:
                    raise ValueError("unexpected temporal state")
                self.data = (img, prev, result[0])
            return result

        model.extract_img_feat_selective = extract
        for i, layer in enumerate(model.pts_bbox_head.transformer.encoder.layers):
            sca = layer.attentions[1]
            sca.forward = tap(sca, i, self)

    @torch.no_grad()
    def flush(self):
        if self.data is None:
            return
        from projects.mmdet3d_plugin.utils.bev_scheduler_offline import build_patch_dependency_table

        if self.seen != set(range(6)):
            raise ValueError(f"{self.token}: incomplete SCA layers {self.seen}")
        img, prev, ref = self.data
        H, W = img.shape[-2:]
        scene = self.frames.loc[self.token, "scene_token"]
        if scene not in self.tables:
            with np.load(self.geom/f"calib_{scene}.npz") as meta:
                enc = self.model.pts_bbox_head.transformer.encoder
                self.tables[scene] = build_patch_dependency_table(
                    self.model.pc_range, meta["lidar2img"], (H, W),
                    self.model.bev_h, self.model.bev_w, enc.num_points_in_pillar,
                    H//32, W//32, 0)
        cams = footprint(self.tables[scene], self.lock[self.token+"_S"])
        tab = self.boxes[self.boxes.token == self.token]

        for cam, ids in enumerate(cams):
            ct = tab[tab.cam == cam]
            if not ids:
                assert ct.empty
                for (i, c, l), hh in self.hist.items():
                    if c == cam:
                        self.native_rows.append((self.token, cam, i, l, 0, int(hh.sum())))
                continue

            old = ast.literal_eval(ct.loc[ct.stage == "G0", "single_box"].item())
            grid = raster(ids, H//32, W//32, H, W)
            tests = [("control", -1, -1, [old], None)]
            for g in (0, 32, 64):
                anchor = ct[(ct.stage == "G3") & (ct.guard == g) & (ct.halo == 32)].iloc[0]
                for kind, cores, seam in plans(grid, g, (H, W)):
                    boxes = tuple(expand(b, 32, (0, 0), (0, 0, H, W)) for b in cores)
                    saved = ast.literal_eval(anchor.single_box if kind == "one"
                                             else anchor.serial_boxes)
                    if boxes != ((saved,) if kind == "one" else saved):
                        raise ValueError(f"G3 geometry mismatch: {self.token} cam={cam} {kind}")
                    tests.extend((kind, g, h, cores, seam) for h in (0, 32, 64))

            meta = self.model._backbone_feat_meta
            for kind, g, h, cores, seam in tests:
                fields = []
                for l, (stride, native_stride) in enumerate(zip(FPN, meta["strides"])):
                    r = ref[l][0, cam]
                    err = (prev[l][0, cam]-r).abs().mean(0).cpu().numpy()
                    hw = tuple(min(a, b) for a, b in
                               zip(meta["shapes"][l][-2:], r.shape[-2:]))
                    base = np.zeros(err.shape, bool)
                    sl = slices(Tile(old, old), old, stride, native_stride, hw)
                    if sl:
                        base[sl[:2]] = True
                    fields.append((hw, base, np.zeros_like(base), err, np.zeros_like(base)))

                for b in cores:
                    core = (max(b[0], old[0]), max(b[1], old[1]),
                            min(b[2], old[2]), min(b[3], old[3]))
                    if core[2] <= core[0] or core[3] <= core[1]:
                        continue
                    src = old if kind == "control" else expand(core, h, old, old)
                    y, x, r, c = src
                    fs = cnn(self.model, img[:, cam, :, y:r, x:c])
                    for l, (stride, native_stride) in enumerate(zip(FPN, meta["strides"])):
                        hw, base, fresh, err, band = fields[l]
                        sl = slices(Tile(core, src), old, stride, native_stride, hw)
                        if not sl:
                            continue
                        dy, dx, sy, sx = sl
                        got = fs[l][0, :, sy, sx]
                        want = ref[l][0, cam, :, dy, dx]
                        if kind == "control":
                            torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-4)
                        fresh[dy, dx] = True
                        err[dy, dx] = (got-want).abs().mean(0).cpu().numpy()
                        if seam:
                            axis, k = seam
                            sl1 = (dy, dx)[axis]
                            pos = old[axis]+(np.arange(sl1.start, sl1.stop)
                                             -old[axis]//native_stride)*stride
                            near = abs(pos-k) < 32
                            band[dy, dx] |= near[:, None] if axis == 0 else near[None, :]

                for l, (_, base, fresh, err, band) in enumerate(fields):
                    for i in range(6):
                        hh = self.hist[i, cam, l]
                        if hh.shape != base.shape:
                            raise ValueError("SCA and FPN canvas shapes differ")
                        n = int(hh[base].sum())
                        if kind == "control":
                            self.native_rows.append(
                                (self.token, cam, i, l, n, int(hh[~base].sum())))
                            continue
                        valid = base & fresh
                        edge = valid & band
                        self.details.append((
                            self.token, cam, i, l, kind, g, h, n, int(hh[valid].sum()),
                            float(np.sum(hh[base]*err[base])),
                            float(np.sum(hh[valid]*err[valid])),
                            int(hh[edge].sum()), float(np.sum(hh[edge]*err[edge]))))

        self.completed.add(self.token)
        print("完成诊断帧", len(self.completed), "/", len(self.target), self.token, flush=True)
        self.data = None
        self.seen.clear()
        self.hist.clear()

    def finish(self):
        self.flush()
        if self.completed != self.target:
            raise ValueError("未覆盖全部 G3 目标帧")
        cols = "token cam layer level route guard halo native kept err_all err_kept edge err_edge"
        d = pd.DataFrame(self.details, columns=cols.split())
        d.to_csv(self.opt.out/"detail.csv", index=False)
        pd.DataFrame(self.native_rows, columns=
                     "token cam layer level native_fresh native_history".split()).to_csv(
                         self.opt.out/"native_reads.csv", index=False)

        keys = ["route", "guard", "halo"]
        def summarize(group):
            t = d.groupby(group)[["native","kept","err_all","err_kept","edge","err_edge"]].sum()
            t["miss_pct"] = 100*(1-t.kept/t.native.replace(0, np.nan))
            for name, num, den in [("mae_all","err_all","native"),
                                   ("mae_kept","err_kept","kept"),
                                   ("mae_seam","err_edge","edge")]:
                t[name] = t[num]/t[den].replace(0, np.nan)
            return t

        per = summarize(keys+["token"])
        per.to_csv(self.opt.out/"by_frame.csv")
        summarize(keys+["layer","level"]).to_csv(self.opt.out/"by_level.csv")
        t = summarize(keys)
        t["worst_frame_miss_pct"] = per.miss_pct.groupby(level=keys).max()
        t.to_csv(self.opt.out/"summary.csv")
        super().finish()


if __name__ == "__main__":
    experiment.Experiment = Probe
    runpy.run_path(str(Path(__file__).with_name("worker.py")), run_name="__main__")
