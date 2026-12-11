#!/usr/bin/env bash
set -euo pipefail
THOR=${THOR:-/home/uestc/uniad}
AE=${AE:-/home/uestc/uniad_qcbev_export}
P="$THOR/tools/test/qcbev_roi"
ROOT="$THOR/work_dirs/Thor_ROI_Graph_BCD2/20261211_091028"
: "${OUT:?export OUT to a fresh experiment directory}"
N=${N:-20}
kind=${1:?use trace, check, data, report, or accuracy}
read -ra arms <<< "${ARMS:-A B C}"
gate=${GRAPH:-0}
D="$OUT/f${N}_graph${gate}"
TRACE=${TRACE_DIR:-$ROOT/trace_E900_f${N}}
export PYTHONPATH="$AE:$P:$THOR/tools/test/qcbev_original_baseline${PYTHONPATH:+:$PYTHONPATH}"
cd "$AE"
if [[ $kind == trace ]]; then
    if [[ ! -s $TRACE/COMPLETE.json ]]; then
        python "$P/offline_capture.py" --out "$TRACE" --mode trace --case E900 --frames "$N" --seed 3260233994
        python "$P/online_test.py" --out "$TRACE"
    fi
    exit
fi
if [[ $kind == report ]]; then
    python "$P/one_report.py" "$D" "${arms[@]}"; exit
fi
if [[ $kind == accuracy ]]; then
    for a in "${arms[@]}"; do python "$P/accuracy.py" --out "$D/$a"; done
    python - "$D" "${arms[@]}" <<'PY'
import json,sys
from pathlib import Path
import pandas as pd
d=Path(sys.argv[1])
t=pd.DataFrame({a:json.loads((d/a/"accuracy.json").read_text()) for a in sys.argv[2:]})
t.to_csv(d/"accuracy_comparison.csv")
print(t.to_string())
PY
    exit
fi
[[ $kind == data || $kind == check ]]
test -s "$TRACE/COMPLETE.json"
test -s "$TRACE/schedule.npz"
if [[ $N == 20 ]]; then : "${GEOM:?export GEOM to your G03/data directory}"; test -s "$GEOM/by_camera.csv"; fi
for a in "${arms[@]}"; do
    [[ $a =~ ^[ABC]$ ]]
    if [[ $kind == check && $a == A ]]; then continue; fi
    d="$D/$a"
    if [[ $kind == check ]]; then d="$D/check_$a"; fi
    if [[ -s $d/COMPLETE.json ]]; then echo "Reusing $d"; continue; fi
    mkdir -p "$D"
    mkdir "$d"
    python - "$ROOT" "$TRACE" "$d" "$a" "$N" "$kind" "$gate" "$OUT" "${GEOM:-}" <<'PY'
import json,sys
from pathlib import Path
root,tr,d=map(Path,sys.argv[1:4])
a,n,kind,graph,out,geom=sys.argv[4:]
cfg=json.loads((root/"union_abc_f20_Ff8dTf/A_eager/settings.json").read_text())
trace_cfg=json.loads((tr/"settings.json").read_text())
assert (tr/"COMPLETE.json").is_file()
assert trace_cfg["frames"]==int(n) and trace_cfg["case"]=="E900" and trace_cfg["seed"]==cfg["seed"]
source=Path(out)/"f20_graph0"/a
graph_from=str(source) if graph=="1" and a!="A" else None
if graph_from: assert (source/"COMPLETE.json").is_file()
cfg.update(mode="baseline",encoder=True,no_graph=not bool(graph_from),graphs=16 if graph_from else 0,
    catalog=[],lock=str(tr.resolve()),final=None,table=None,audit=False,check=False,
    frames=int(n),single_arm=a,single_check=kind=="check",graph_from=graph_from,
    g03_dir=str(Path(geom).resolve()) if geom and int(n)==20 else None)
(d/"settings.json").write_text(json.dumps(cfg,indent=2))
(d/"START").touch()
PY
    python -m torch.distributed.run --standalone --nproc_per_node=1 \
        "$P/tight_one.py" "$d" 2>&1 | tee "$d/run.log"
    test -s "$d/COMPLETE.json"
done
