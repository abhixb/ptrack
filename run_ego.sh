#!/usr/bin/env bash
# Depth, dense and query tracking, then reports, for the two HumanEgo clips.
cd "$(dirname "$0")/scripts" || exit 1
PY=../.venv/bin/python
run() {
  local clip=$1 ep=$2 a=$3 b=$4
  $PY ego_geometry.py --clip "$clip" --ep "$ep" || { echo "FAILED geometry $ep"; return; }
  $PY track.py --ep "$ep" && $PY ego_report.py --ep "$ep" --names "$a" "$b" || echo "FAILED dense $ep"
  $PY track_query.py --ep "$ep" && $PY ego_report.py --ep "$ep" --tag top_query --names "$a" "$b" || echo "FAILED query $ep"
  echo "CLIP_DONE $ep"
}
run serve_bread/aria/mps_serve_bread_040_vrs he_bread bread plate
run water_flowers/aria/mps_water_flowers_041_vrs he_water faucet pot
echo EGO_DONE
