#!/usr/bin/env bash
# Memory-reduced retry: query mode first, dense with a coarser voxel afterwards.
cd "$(dirname "$0")/scripts" || exit 1
PY=../.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
query() { $PY track_query.py --ep "$1" --per_obj 20 --kf_stride 2 && $PY ego_report.py --ep "$1" --tag top_query --names "$2" "$3" || echo "FAILED query $1"; }
dense() { $PY track.py --ep "$1" --voxel 0.05 --tag top_v0.05 && $PY ego_report.py --ep "$1" --tag top_v0.05 --names "$2" "$3" || echo "FAILED dense $1"; }
while pgrep -f "ego_geometr[y]" >/dev/null; do sleep 5; done
query he_bread bread plate
echo "QUERY_DONE he_bread"
query he_water faucet pot
echo "QUERY_DONE he_water"
dense he_bread bread plate
dense he_water faucet pot
echo EGO_DONE
