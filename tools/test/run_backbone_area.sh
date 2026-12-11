#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
mode=${1:-full}
if (( $# )); then shift; fi
scripts=tools/test/backbone_area
python_bin=${PYTHON:-python}
case "$mode" in
  smoke) defaults=(--shapes 8 --scenes 1 --repeats 1 --warmup 1) ;;
  full) defaults=(--shapes 100 --scenes 3 --repeats 2 --warmup 2) ;;
  report) exec "$python_bin" "$scripts/report.py" "$@" ;;
  *) echo 'Usage: bash tools/test/run_backbone_area.sh [smoke|full|report] ...' >&2; exit 2 ;;
esac
config=${CONFIG:-projects/configs/stage2_e2e/base_e2e_tf32.py}
checkpoint=${CHECKPOINT:-ckpts/uniad_base_e2e.pth}
out=${OUT_DIR:-work_dirs/backbone_area_all/${mode}_$(date +%Y%m%d_%H%M%S)_$$}
for path in "$config" "$checkpoint" tools/test/figure3_thor/profile_figure3_thor.py; do
  if [[ ! -f "$path" ]]; then echo "Missing file: $path" >&2; exit 1; fi
done
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
"$python_bin" -c 'import numpy, matplotlib, torch, mmcv; assert torch.cuda.is_available(), "CUDA unavailable"'
echo "Run directory: $out"
"$python_bin" -u "$scripts/collect.py" "$config" "$checkpoint" "${defaults[@]}" "$@" --out "$out"
"$python_bin" "$scripts/report.py" "$out"
echo "Results: $out"
