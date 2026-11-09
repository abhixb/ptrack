#!/bin/bash
# track + analyze every clip, then the comparison runs
cd "$(dirname "$0")/scripts"
export HF_HUB_OFFLINE=1
PY=../.venv/bin/python
run() { echo "== $*"; $PY track.py "$@" > ../cache/log_track_$(echo "$*" | tr ' -' '__').log 2>&1 || echo "FAIL track $*"; }
for ep in 83 26 2 157; do run --ep $ep; done
run --ep 2 --geom joint --voxel 0.02
run --ep 2 --voxel 0.005
if [ ! -f ../outputs/2/top_v0.005/tracks.npz ]; then
  # plan fallback: grasp segment only (first close at 211, +-40 frames, start snapped to the 16-frame mask keyframes)
  run --ep 2 --voxel 0.005 --start 160 --end 251 --tag top_v0.005_seg
  run --ep 2 --voxel 0.02 --start 160 --end 251 --tag top_v0.02_seg
fi
for ep in 40 83 26 2 157; do $PY analyze.py --ep $ep > ../cache/log_analyze_$ep.log 2>&1 || echo "FAIL analyze $ep"; done
$PY analyze.py --ep 2 --tag joint_v0.02 > ../cache/log_analyze_2_joint.log 2>&1 || echo "FAIL analyze joint"
[ -f ../outputs/2/top_v0.005/tracks.npz ] && { $PY analyze.py --ep 2 --tag top_v0.005 > ../cache/log_analyze_2_v005.log 2>&1 || echo "FAIL analyze v0.005"; }
for tag in top_v0.005_seg top_v0.02_seg; do
  [ -f ../outputs/2/$tag/tracks.npz ] && { $PY analyze.py --ep 2 --tag $tag > ../cache/log_analyze_2_$tag.log 2>&1 || echo "FAIL analyze $tag"; }
done
$PY make_tables.py > /dev/null 2>&1 || echo "FAIL tables"
echo ALL_DONE
