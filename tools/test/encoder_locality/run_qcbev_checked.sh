#!/usr/bin/env bash
set -euo pipefail

THOR=/home/uestc/uniad
AE="${AE_ROOT:-/home/uestc/uniad_qcbev_export}"
PY=/home/uestc/.venvs/uniad/bin/python
EXPORTER="$THOR/tools/test/encoder_locality/export_qcbev_queries.py"
FRAMES="${1:-12}"
BUDGET="${2:-700}"
CKPT="$(realpath -m "${CHECKPOINT:-${CKPT:-$THOR/ckpts/uniad_base_e2e.pth}}")"
CFG=projects/configs/stage2_e2e/base_e2e.py

cd "$AE"
export PYTHONPATH="$AE${PYTHONPATH:+:$PYTHONPATH}"
BASE="$THOR/work_dirs/Thor_SCA_RealMasks_b${BUDGET}"
mkdir -p "$BASE"
RUN="$(mktemp -d "$BASE/$(date +%Y%m%d_%H%M%S)_f${FRAMES}_XXXX")"
exec > >(tee "$RUN/run.log") 2>&1
echo "本次目录：$RUN"

for f in "$EXPORTER" "$CFG" "$CKPT" tools/test_subset.py; do
    [[ -s "$f" ]] || { echo "缺少文件：$f"; exit 1; }
done
"$PY" -m py_compile "$EXPORTER"

echo "===== 1. 修复 AE 数据接口 ====="
"$PY" - <<'PY'
from pathlib import Path
import shutil

base = Path("projects/mmdet3d_plugin/datasets")
dataset = base / "nuscenes_e2e_dataset.py"
loader = base / "pipelines/loading.py"

def replace_once(text, old, new):
    if new in text:
        return text
    if text.count(old) != 1:
        raise RuntimeError(f"源码与固定版本不匹配，定位失败：{old}")
    return text.replace(old, new, 1)

s = dataset.read_text()
start = s.index("    def load_annotations(")
end = s.index("        elif self.file_client_args['backend'] == 'petrel':", start)
disk = replace_once(
    s[start:end],
    "data = pickle.loads(self.file_client.get(ann_file))",
    'data = (pickle.load(ann_file) if callable(getattr(ann_file, "read", None))\n'
    '                    else pickle.loads(self.file_client.get(ann_file)))',
)
s = s[:start] + disk + s[end:]
s = replace_once(s, "can_bus[3:7] = rotation\n",
                 "can_bus[3:7] = rotation.elements\n")

loader_src = replace_once(
    loader.read_text(),
    "            img_path = os.path.join(self.img_root, img_path)",
    """            joined = os.path.join(self.img_root, img_path)
            if (self.file_client_args['backend'] == 'disk'
                    and not os.path.isfile(joined) and os.path.isfile(img_path)):
                joined = img_path
            img_path = joined""",
)

edits = {dataset: s, loader: loader_src}
for path, source in edits.items():
    compile(source, str(path), "exec")
for path, source in edits.items():
    if path.read_text() != source:
        backup = path.with_name(path.name + ".before_qcbev_compat")
        if not backup.exists():
            shutil.copy2(path, backup)
        tmp = path.with_name(path.name + ".qcbev_tmp")
        tmp.write_text(source)
        tmp.replace(path)
    print("OK", path)
PY

echo "===== 2. 独立检查数据链路和模型链路 ====="
"$PY" -u - "$CFG" "$CKPT" "$BUDGET" <<'PY'
import gc
import sys
import traceback

import torch
from mmcv import Config
from mmcv.parallel import collate
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from projects.mmdet3d_plugin.uniad.detectors import uniad_track

config_path, checkpoint, budget = sys.argv[1:]

def check_data():
    cfg = Config.fromfile(config_path)
    test = cfg.data.test
    test.test_mode = True
    test.pop("samples_per_gpu", None)
    ds = build_dataset(test)
    if len(ds) < 2:
        raise ValueError(f"验证集只有 {len(ds)} 帧")
    for i in range(2):
        sample = ds[i]
        if sample is None or "img" not in sample or "img_metas" not in sample:
            raise ValueError(f"第 {i} 帧缺少 img 或 img_metas")
        collate([sample], samples_per_gpu=1)
        print(f"  frame={i} token={ds.data_infos[i]['token']} 读取、变换和组批通过")

def check_model():
    if not torch.cuda.is_available():
        raise RuntimeError("当前 Python 环境未检测到 CUDA")
    cfg = Config.fromfile(config_path)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.model.scheduler_budget_ms = 9999.0
    cfg.model.bev_budget_ms = float(budget)
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, checkpoint, map_location="cpu")
    model.eval().cuda()
    torch.cuda.synchronize()
    print("  权重加载完成，模型已放到", torch.cuda.get_device_name())

failed = []
for name, check in (("DATA", check_data), ("MODEL", check_model)):
    try:
        check()
        print("PASS", name, flush=True)
    except Exception:
        failed.append(name)
        print("FAIL", name, flush=True)
        traceback.print_exc()
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
if failed:
    raise SystemExit("预检失败：" + ", ".join(failed))
PY

echo "===== 3. 使用真实调度器导出 $FRAMES 帧 ====="
export UNIAD_LATENCY_PATH="$RUN/latency.csv"
export UNIAD_LATENCY_E2E_ONLY=1
export UNIAD_WARMUP_FRAMES=5

"$PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
    "$EXPORTER" "$RUN/masks" tools/test_subset.py \
    --frames "$FRAMES" "$CFG" "$CKPT" \
    --launcher pytorch --inference-only --latency-frames -1 \
    --budget-ms 9999 --bev-budget-ms "$BUDGET" \
    --out "$RUN/results.pkl" --tmpdir "$RUN/collect" \
    --cfg-options dist_params.backend=gloo data.workers_per_gpu=0

echo "===== 4. 核验实际写出的 mask ====="
"$PY" - "$RUN/masks" <<'PY'
import sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
files = sorted(folder.glob("*.npy"))
if not files:
    raise SystemExit("推理已退出，但没有写出部分更新帧的 mask")
counts = []
for path in files:
    ids = np.load(path, allow_pickle=False)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < ids.size < 40000
            or ids.min() < 0 or ids.max() >= 40000 or np.unique(ids).size != ids.size):
        raise ValueError(f"无效 mask：{path}")
    counts.append(ids.size)
q = np.asarray(counts)
print("有效 mask 帧数 =", len(q))
print("Q min / p50 / max =", int(q.min()), float(np.median(q)), int(q.max()))
print("1536 <= Q <= 2560 的帧数 =", int(((q >= 1536) & (q <= 2560)).sum()))
print("MASKS =", folder)
PY
