#!/bin/bash
cd "$(dirname "$0")/scripts"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../.venv/bin/python
$PY track.py --ep 26 > ../cache/log_track_26_retry.log 2>&1 && $PY analyze.py --ep 26 > ../cache/log_analyze_26.log 2>&1 || echo "FAIL 26"
$PY track.py --ep 2 --voxel 0.005 --start 160 --end 251 --tag top_v0.005_seg > ../cache/log_v005_seg.log 2>&1 || {
  echo "seg91 OOM, trying 176-240"
  $PY track.py --ep 2 --voxel 0.005 --start 176 --end 240 --tag top_v0.005_seg > ../cache/log_v005_seg.log 2>&1 \
    && $PY track.py --ep 2 --voxel 0.02 --start 176 --end 240 --tag top_v0.02_seg > ../cache/log_v002_seg.log 2>&1 || echo "FAIL v0.005 seg"; }
$PY track.py --ep 2 --voxel 0.005 > ../cache/log_v005_full.log 2>&1 || echo "v0.005 full OOM again"
for tag in top_v0.005 top_v0.005_seg top_v0.02_seg; do
  [ -f ../outputs/2/$tag/tracks.npz ] && { $PY analyze.py --ep 2 --tag $tag > ../cache/log_analyze_2_$tag.log 2>&1 || echo "FAIL analyze $tag"; }
done
$PY make_tables.py > /dev/null 2>&1
grep -h '"peak_vram_gb"\|"tracker_fps"\|"tag"' ../cache/track_*v0.005*.json 2>/dev/null
echo RETRY_DONE
