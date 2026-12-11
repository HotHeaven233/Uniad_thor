#!/usr/bin/env bash
set -euo pipefail
P=$(cd "$(dirname "$0")" && pwd)
: "${ROOT:?set ROOT to a new absolute experiment directory on Thor}"
[[ $ROOT = /* ]] || { echo "ROOT must be absolute" >&2; exit 2; }
mkdir -p "$ROOT"
CASE=${CASE:-E900}
FRAMES=${FRAMES:-20}
HALO=${HALO:-32}
BATCH=${BATCH:-4}
GRAPHS=${GRAPHS:-16}
MODE=${MODE:-auto}
common=(--halo "$HALO" --batch "$BATCH" --graphs "$GRAPHS" --case "$CASE" --frames "$FRAMES")
if [[ ${IEEE:-0} == 1 ]]; then common+=(--ieee); fi
trace="$ROOT/trace_${CASE}_f${FRAMES}"
catdir=${CATALOG:-$trace}
table=${TABLE:-$ROOT/discover_h${HALO}_b${BATCH}}
experiment="$ROOT/${CASE}_f${FRAMES}_h${HALO}_b${BATCH}"
# All outputs are fresh. Existing completed stages can be used explicitly by later stages.
run() {
    local out=$1
    shift
    echo ">>> $out"
    python "$P/offline_capture.py" --out "$out" "${common[@]}" "$@"
    python "$P/online_test.py" --out "$out"
}
case "${1:-help}" in
trace)
    run "$trace" --mode trace ;;
discover)
    run "$table" --catalog "$catdir" --mode union ;;
design)
    opts=(--catalog "$catdir" --table "$table" --lock "$trace")
    run "${experiment}_native" --mode baseline --lock "$trace"
    run "${experiment}_enc" --mode baseline --lock "$trace" --encoder
    run "${experiment}_union_eager" --mode union "${opts[@]}" --no-graph
    for arm in union serial maxbatch bucket strips auto; do
        run "${experiment}_$arm" --mode "$arm" "${opts[@]}"
    done
    run "${experiment}_combined" --mode "$MODE" "${opts[@]}" --encoder
    python "$P/report.py" --out "${experiment}_report" --runs "${experiment}_"{native,enc,union_eager,union,serial,maxbatch,bucket,strips,auto,combined} ;;
check)
    run "${experiment}_check_$MODE" --catalog "$catdir" --table "$table" --lock "$trace" --mode "$MODE" --encoder --check --audit ;;
quality)
    run "${experiment}_quality_native" --mode baseline --lock "$trace"
    run "${experiment}_quality_$MODE" --catalog "$catdir" --table "$table" --lock "$trace" --mode "$MODE" --encoder
    for arm in native "$MODE"; do python "$P/accuracy.py" --out "${experiment}_quality_$arm"; done ;;
sample)
    run "$ROOT/sample_${CASE}_f${FRAMES}" --catalog "$catdir" --table "$table" --mode "$MODE" --encoder ;;
fit)
    python "$P/fit_final.py" --out "${FITOUT:-$ROOT/fit}" --runs "${@:2}"
    python "$P/plot_areas.py" --fit "${FITOUT:-$ROOT/fit}" --table "$table" ;;
live)
    fit=${FITOUT:-$ROOT/fit}
    run "$ROOT/${TAG:-live}_${CASE}_f${FRAMES}" --catalog "$catdir" --table "$table" --mode "$MODE" --encoder \
        --final "$fit/router.json" --profile "$fit/thor_paper_cost100.json" ;;
baseline)
    run "$ROOT/baseline_${CASE}_f${FRAMES}" --mode baseline ;;
*)
    echo 'Usage: bash run.sh {trace|discover|design|check|quality|sample|fit RUN...|live|baseline}'
    exit 2 ;;
esac
