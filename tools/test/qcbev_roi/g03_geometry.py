import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter

CELL = 32


def truth(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def footprint(table, selected):
    cams = [set() for _ in range(6)]
    for q in selected:
        for cam, patches in table[int(q)].items():
            cams[cam].update(patches)
    return cams


def expand_one(ids, rows, cols):
    result = set()
    for i in ids:
        r, c = divmod(i, cols)
        for rr in range(max(0, r-1), min(rows, r+2)):
            for cc in range(max(0, c-1), min(cols, c+2)):
                result.add(rr*cols + cc)
    return result


def raster(ids, rows, cols, H, W):
    # 复用原版的整数 patch 尺寸，向外对齐至 32 px。
    grid = np.zeros((H//CELL, W//CELL), dtype=bool)
    ph, pw = H//rows, W//cols
    for i in ids:
        r, c = divmod(int(i), cols)
        y, x = r*ph, c*pw
        grid[y//CELL:(y+ph+31)//CELL, x//CELL:(x+pw+31)//CELL] = True
    return grid


def measure(grid, align, halo):
    # 坐标为 (top, left, bottom, right)，右边界和下边界不包含。
    H, W = np.array(grid.shape)*CELL
    pts = np.argwhere(grid)

    def make_box(p):
        lo = np.maximum(0, ((p.min(0)*CELL-halo)//align)*align)
        hi = np.minimum([H, W], -(-((p.max(0)+1)*CELL+halo)//align)*align)
        return tuple(map(int, (*lo, *hi)))

    def hw(b):
        return b[2]-b[0], b[3]-b[1]

    one = make_box(pts)
    h, w = hw(one)
    serial = batch = None

    # 枚举水平或垂直切一刀。两侧都要包含实际占用单元。
    for axis in (0, 1):
        for cut in np.unique(pts[:, axis])[1:]:
            left = pts[:, axis] < cut
            pair = (make_box(pts[left]), make_box(pts[~left]))
            (h1, w1), (h2, w2) = map(hw, pair)
            s = (h1*w1 + h2*w2, pair)
            b = (2*max(h1, h2)*max(w1, w2), pair)
            if serial is None or s < serial:
                serial = s
            if batch is None or b < batch:
                batch = b

    return dict(
        core=int(grid.sum())*CELL**2, single=h*w, single_box=one,
        split_ok=serial is not None,
        serial=serial[0] if serial else h*w,
        serial_boxes=serial[1] if serial else (),
        batch=batch[0] if batch else h*w,
        batch_boxes=batch[1] if batch else (),
    )


def main(a):
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    import projects.mmdet3d_plugin
    from projects.mmdet3d_plugin.utils.bev_scheduler_offline import (
        build_patch_dependency_table,
    )

    cfg = Config.fromfile("projects/configs/stage2_e2e/base_e2e.py")
    cfg.data.test.pop("samples_per_gpu", None)
    cfg.data.test.test_mode = True
    ds = build_dataset(cfg.data.test)
    index = {str(v["token"]): i for i, v in enumerate(ds.data_infos)}
    head = cfg.model.pts_bbox_head
    enc = head.transformer.encoder

    frames = pd.read_csv(a.trace/"data/frames.csv",
                         dtype={"token": str, "scene_token": str}).sort_values("frame_idx")
    if len(frames) != 20 or not frames.token.is_unique:
        raise ValueError("预期 E900 的 20 个唯一帧 token")

    geo = json.loads((a.trace/"geometry.json").read_text())
    by_token = {r["token"]: r for r in geo}
    with np.load(a.trace/"schedule.npz", allow_pickle=False) as z:
        selected = {k[:-2]: z[k] for k in z.files if k.endswith("_S")}

    wanted = set(frames.loc[truth(frames.scheduled), "token"])
    postwarm = set(frames.loc[truth(frames.scheduled) & ~truth(frames.is_warmup), "token"])
    if len(by_token) != len(geo) or set(by_token) != wanted or set(selected) != wanted:
        raise ValueError("frames.csv、geometry.json、schedule.npz 的调度 token 未对齐")

    a.out.mkdir(parents=True, exist_ok=False)
    checks, jobs = [], []

    for scene, part in frames.groupby("scene_token", sort=False):
        scheduled = part.loc[truth(part.scheduled)]
        if scheduled.empty:
            continue

        # 原版依赖表按场景建立。读该场景在本 trace 中首帧的真实 pipeline 元数据。
        seed = part.iloc[0].token
        meta = ds[index[seed]]["img_metas"]
        while not isinstance(meta, dict):
            meta = meta[0] if isinstance(meta, (tuple, list)) else meta.data
        if str(meta["sample_idx"]) != seed or str(meta["scene_token"]) != scene:
            raise ValueError(f"标定 token 不匹配：{seed}")

        H, W = map(int, meta["img_shape"][0][:2])
        mats = np.asarray(meta["lidar2img"])
        if H % 32 or W % 32 or mats.shape != (6, 4, 4):
            raise ValueError(f"不支持的相机输入：{H}x{W}, {mats.shape}")
        np.savez(a.out/f"calib_{scene}.npz", token=seed, hw=[H, W], lidar2img=mats)

        def table(rows, cols):
            return build_patch_dependency_table(
                enc.pc_range, mats, (H, W), head.bev_h, head.bev_w,
                enc.num_points_in_pillar, rows, cols, 0,
            )

        print(f"scene={scene[:8]} calib={seed[:8]} image={H}x{W}", flush=True)
        coarse = table(8, 14)
        fine = table(H//32, W//32)

        for f in scheduled.itertuples():
            r, ids = by_token[f.token], selected[f.token]
            if (r["H"], r["W"], r["rows"], r["cols"]) != (H, W, 8, 14):
                raise ValueError(f"trace 与标定的尺寸或网格不同：{f.token}")
            if len(r["patches"]) != 6 or ids.ndim != 1 or ids.dtype.kind not in "iu":
                raise ValueError(f"异常的 patch 或 query 记录：{f.token}")
            if not ((ids >= 0) & (ids < len(coarse))).all():
                raise ValueError(f"query 越界：{f.token}")

            small = footprint(coarse, ids)
            pixels = footprint(fine, ids)
            for cam in range(6):
                g0_ids = expand_one(small[cam], 8, 14)
                ref = set(r["patches"][cam])
                g0 = raster(g0_ids, 8, 14, H, W)
                pos = np.argwhere(g0)
                bh, bw = (pos.max(0)-pos.min(0)+1)*32 if len(pos) else (0, 0)
                old = (getattr(f, f"cam{cam}_crop_h"), getattr(f, f"cam{cam}_crop_w"))
                ok = g0_ids == ref and (bh, bw) == old
                checks.append(dict(token=f.token, cam=cam, ok=ok,
                                   missing=sorted(ref-g0_ids), extra=sorted(g0_ids-ref),
                                   calc_hw=(bh, bw), old_hw=old))

                if g0_ids and f.token in postwarm:
                    g1 = raster(small[cam], 8, 14, H, W)
                    g2 = raster(pixels[cam], H//32, W//32, H, W)
                    jobs.append((f.token, cam, g0, g1, g2))
        del coarse, fine

    checks = pd.DataFrame(checks)
    checks.to_csv(a.out/"g0_check.csv", index=False)
    bad = checks.loc[~checks.ok]
    if len(bad):
        raise SystemExit("G0 不一致，已停止。首批差异：\n" + bad.head().to_string(index=False))
    print(f"G0 PASS {len(checks)}/{len(checks)} 个帧-相机组合；"
          f"预热后调度帧 {len(postwarm)}，活跃相机调用 {len(jobs)}", flush=True)

    rows = []
    for token, cam, g0, g1, g2 in jobs:
        if not g1.any() or not g2.any():
            raise ValueError(f"同一投影改变网格后相机可见性发生变化：{token} cam={cam}")
        stages = [("G0", 0, 0, g0, 32), ("G1", 0, 0, g1, 32), ("G2", 0, 0, g2, 32)]
        for guard in a.guard:
            protected = maximum_filter(g2, size=2*(guard//32)+1, mode="constant", cval=0)
            for halo in a.halo:
                stages.append(("G3", guard, halo, protected, 64))
        for stage, guard, halo, grid, align in stages:
            costs = measure(grid, align, halo)
            rows.append(dict(token=token, cam=cam, stage=stage, guard=guard,
                             halo=halo, **costs))

    d = pd.DataFrame(rows)
    d["best"] = d[["single", "serial", "batch"]].min(axis=1)
    d.to_csv(a.out/"by_camera.csv", index=False)
    totals = d.groupby(["stage", "guard", "halo"])[
        ["core", "single", "serial", "batch", "best"]
    ].sum()
    base = totals.loc[("G0", 0, 0), "single"]
    for col in ("single", "serial", "batch", "best"):
        totals[col+"_save_pct"] = 100*(1-totals[col]/base)
    totals["split_vs_single_pct"] = 100*(1-totals.serial/totals.single)
    totals.to_csv(a.out/"summary.csv")

    print(f"\nG0 单框总面积 = {base:,} px")
    print(totals.round(2).to_string())
    print("\n结果目录", a.out.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--guard", type=int, nargs="+", default=[0, 32, 64])
    p.add_argument("--halo", type=int, nargs="+", default=[0, 32, 64])
    a = p.parse_args()
    if any(g < 0 or g % 32 for g in a.guard) or min(a.halo) < 0:
        p.error("guard 要用非负的 32 像素倍数，halo 要非负")
    a.guard, a.halo = sorted(set(a.guard)), sorted(set(a.halo))
    main(a)
