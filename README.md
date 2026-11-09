# ptrack

Object point tracks for an ego-to-robot pipeline on YAM arms. TrackEverything produces 3D object tracks from
video; a small policy is meant to be trained on them.

## Layout

- `scripts/` pipeline: episode table and clip extraction, Pi3 geometry, Grounded-SAM-2 masks, dense and
  query-point tracking, analysis and overlays. `ego_geometry.py` and `ego_report.py` handle HumanEgo (Aria) clips
  with real head poses.
- `run_*.sh` batch drivers for the robot clips (`run_all`, `run_retry`, `run_showcase`) and HumanEgo clips
  (`run_ego`, `run_ego2` with reduced memory).
- `outputs/` reports (`tracking_report.md`, `inspect_report.md`, `tables.md`), per-clip metrics, centroid plots
  and mask sheets. Tracks, videos and 3D views are not committed.

## Setup

- Python env with torch 2.5 (cu121), `torch_scatter`, `transformers<5`, hydra, plotly, opencv, PyAV.
- Clone TrackEverything into `third_party/trackeverything`
  (https://github.com/ayushjain1144/trackeverything, tested at `dfb29b5`).
- Data: `Dimios45/yam-pick-duster-200` (+ `-ee` metadata) into `data/`; HumanEgo (`Leo-TX/HumanEgo`, CC BY-NC 4.0)
  into `data/humanego/`.
