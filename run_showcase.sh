#!/bin/bash
# wait for the in-flight batch job, run ep 59 end to end, then resume the paused batch
cd "$(dirname "$0")/scripts"
export HF_HUB_OFFLINE=1
PY=../.venv/bin/python
while pgrep -f "python track.py" > /dev/null; do sleep 5; done
$PY segment.py --ep 59 > ../cache/log_seg_59.log 2>&1 && $PY mask_sheet.py 59 \
  && $PY geometry.py --ep 59 > ../cache/geom_59.log 2>&1 \
  && $PY track.py --ep 59 > ../cache/log_track_59.log 2>&1 \
  && $PY analyze.py --ep 59 > ../cache/log_analyze_59.log 2>&1 && echo SHOWCASE_OK || echo SHOWCASE_FAIL
kill -CONT 23084
echo RESUMED
