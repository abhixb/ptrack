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

## CoTracker3 cup benchmark

Run from the repository root with the existing CUDA environment and
`transformers==4.57.6`, `h5py`, and SciPy. The cup benchmark is independent of
the older duster and HumanEgo commands.

```bash
git clone https://github.com/facebookresearch/co-tracker.git third_party/cotracker
git -C third_party/cotracker checkout 82e02e8029753ad4ef13cf06be7f4fc5facdda4d
mkdir -p weights
curl -fL https://huggingface.co/facebook/cotracker3/resolve/bf55ea50d4390e1820a267f131cd6587240fb2c5/scaled_online.pth \
  -o weights/cotracker3_online.pth
.venv/bin/python scripts/fetch_cup_episodes.py d1 d2 d3
.venv/bin/python scripts/bench_cotracker.py baseline
.venv/bin/python scripts/bench_cotracker.py diagnose
```

The per-frame fallback uses the public BootsTAPNext checkpoint when reduced-step CoTracker
and constant-velocity replay miss the quality criteria. Set up this comparison with:

```bash
git clone https://github.com/google-deepmind/tapnet.git third_party/tapnet
git -C third_party/tapnet checkout ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b
curl -fL https://huggingface.co/google/tapnet/resolve/5d3fb48e76c5422841e38501514121e251beabb7/bootstapnext.pth   -o weights/bootstapnext.pth
```

The data downloader range-reads one HDF5 member per archive and records the
source member beside each file. The config pins the gold checkpoint and contains
the first-frame cup prompts. TrackEverything also needs its DINOv2 backbone.
Gold inference and propagated masks are cached under `cache/cotracker`. Remove
the affected episode cache before changing its source recording or prompt.

Run `.venv/bin/python scripts/bench_cotracker.py evaluate` to run the lifting, point-count,
and step sweeps. On the RTX 4090, add `--pace-4090` to `evaluate` to collect paced timings.
Replay runs SAM2 on frames as they arrive when the mask gate is active.
The tracker publishes observations when each causal window completes. The
first estimates from overlapping windows feed the rigid fit once.

## Round 3 pose benchmark

The [round-3 summary](results/round3_summary.md) links the phase reports.
The immutable benchmark settings are in
[baseline_r2.yaml](configs/baseline_r2.yaml). Round-3 experiments load the
separate [round3.yaml](configs/round3.yaml).

```bash
.venv/bin/python scripts/bench_round3.py phase0
.venv/bin/python scripts/bench_round3.py phase1
.venv/bin/python scripts/bench_round3.py phase2
```

Run phase 3 in parallel on the RTX 4090. This command only needs the raw
episodes and the baseline checkpoints. It does not need TrackEverything labels.

```bash
.venv/bin/python scripts/bench_round3.py phase3
```

RoboTracker source and checkpoint revisions are pinned in the round-3 config.
Install the source with `.venv/bin/python -m pip install -e third_party/robotrack`.
Place the public RoboTrack-Bench data and its metadata in `data/RoboTrack-Bench`.
The official full benchmark also needs the separately distributed Ego-Exo4D clips.

```bash
.venv/bin/python scripts/round3_robotracker.py causality
.venv/bin/python scripts/round3_robotracker.py pose
.venv/bin/python scripts/round3_robotracker.py robotracker
.venv/bin/python scripts/round3_robotracker.py cotracker3_step2
.venv/bin/python scripts/round3_sim.py
.venv/bin/python scripts/round3_episodes.py fetch
.venv/bin/python scripts/round3_episodes.py evaluate
.venv/bin/python scripts/round3_summary.py
```

The simulation runner selects a bounded RoboTrack-15M subset. The episode
runner streams only through the requested HDF5 member count for each clutter
archive. Both save per-episode results, and the simulation and expanded
episode runs resume from their caches.
