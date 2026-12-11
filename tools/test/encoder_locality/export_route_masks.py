import importlib.machinery
import os
import runpy
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1]).resolve()
entry = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=False)
sys.argv = [str(entry), *sys.argv[3:]]
sys.path[:0] = [str(entry.parent), str(Path.cwd())]
target = "projects.mmdet3d_plugin.uniad.detectors.uniad_track"
saved = set()

class Hook:
    def find_spec(self, fullname, path, target_module=None):
        if fullname != target:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        original_load = spec.loader.exec_module

        def load(mod):
            original_load(mod)
            original = mod.get_bev_features_selective

            def record(*args, **kw):
                result = original(*args, **kw)
                if (kw["strategy"] == "compute" and kw["prev_bev"] is not None
                        and kw["l2g_r_prev"] is not None):
                    ids = np.asarray(sorted(kw["S"]), dtype=np.int64)
                    if 0 < ids.size < 40000:
                        token = str(kw["img_metas"][0]["sample_idx"])
                        if Path(token).name != token:
                            raise ValueError(token)
                        tmp = out / f"{token}.{os.getpid()}.tmp"
                        with tmp.open("wb") as f:
                            np.save(f, ids, allow_pickle=False)
                        tmp.replace(out / f"{token}.npy")
                        saved.add(token)
                return result

            mod.get_bev_features_selective = record

        spec.loader.exec_module = load
        return spec

sys.meta_path.insert(0, Hook())
runpy.run_path(str(entry), run_name="__main__")
print(f"已导出 {len(saved)} 个非零、非全量的真实帧 mask 到 {out}", flush=True)
if not saved:
    raise SystemExit("没有记录到符合条件的 compute 帧，请检查调度配置与导出日志。")
