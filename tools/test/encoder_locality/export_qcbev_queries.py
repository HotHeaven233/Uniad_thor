import inspect
import os
import runpy
import sys
from functools import wraps
from pathlib import Path

import numpy as np

out = Path(sys.argv[1]).resolve()
entry = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=False)
sys.argv = [str(entry), *sys.argv[3:]]
sys.path[:0] = [str(Path.cwd()), str(entry.parent)]

from projects.mmdet3d_plugin.uniad.detectors import uniad_track as track

original_track = track.UniADTrack.simple_test_track
signature = inspect.signature(original_track)
seen = set()

@wraps(original_track)
def ensure_scene_table(self, *args, **kwargs):
    metas = signature.bind(self, *args, **kwargs).arguments["img_metas"]
    scene = str(metas[0]["scene_token"])
    if scene not in seen:
        folder = self._scene_table_dir
        path = Path(folder) / (scene + ".pkl")
        if not path.is_file() or path.stat().st_size == 0:
            cfg = self.offline_config
            table = track.build_patch_dependency_table(
                pc_range=self.pc_range,
                lidar2img=track.extract_lidar2img(metas),
                img_shape=metas[0]["img_shape"][0][:2],
                bev_h=self.bev_h,
                bev_w=self.bev_w,
                num_points_in_pillar=self.pts_bbox_head.transformer.encoder.num_points_in_pillar,
                n_patch_h=cfg["n_patch_h"],
                n_patch_w=cfg["n_patch_w"],
                patch_expand=cfg["patch_expand"],
            )
            track.save_scene_table(scene, table, folder)
            print("BUILT scene table", scene, flush=True)
        seen.add(scene)
    return original_track(self, *args, **kwargs)

track.UniADTrack.simple_test_track = ensure_scene_table

original_select = track.get_bev_features_selective
saved = {}

@wraps(original_select)
def record(*args, **kw):
    result = original_select(*args, **kw)
    if kw["strategy"] == "compute" and kw["prev_bev"] is not None and kw["l2g_r_prev"] is not None:
        ids = np.asarray(sorted(kw["S"]), dtype=np.int64)
        if 0 < len(ids) < 40000:
            token = str(kw["img_metas"][0]["sample_idx"])
            if Path(token).name != token:
                raise ValueError(token)
            tmp = out / f"{token}.{os.getpid()}.tmp"
            with tmp.open("wb") as f:
                np.save(f, ids, allow_pickle=False)
            tmp.replace(out / (token + ".npy"))
            saved[token] = len(ids)
            print(f"MASK {token} Q={len(ids)}", flush=True)
    return result

track.get_bev_features_selective = record
runpy.run_path(str(entry), run_name="__main__")

if not saved:
    raise SystemExit("本次没有导出部分更新帧，请查看 export.log。")
q = np.asarray(list(saved.values()))
print("真实 mask 帧数 =", len(q), flush=True)
print("Q min/p50/max =", q.min(), np.median(q), q.max(), flush=True)
print("1536 <= Q <= 2560 的帧数 =", ((q >= 1536) & (q <= 2560)).sum(), flush=True)
