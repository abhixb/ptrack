# Tests and results

Cup pose tracking on `mzxuan/real_world_data` (`put_cup_in_bowl`, camera3 RGB-D), recordings d1, d2, d3
(`data/5/episode5.hdf5` from each archive). Reference is sparse TrackEverything on the same queries and depth.

**Acceptance:** translation <=5 mm median / <=15 mm p95, rotation <=5 deg median / <=15 deg p95, <=5% held fits,
plus 10 Hz paced replay on an RTX 4090 with zero drops and p95 latency and observation age <=0.30 s.

**Status: NO-GO.** No configuration passes on all three recordings, and the 4090 timing gate has not been run.

## Round 2 - CoTracker3 benchmark

Details: [benchmark.md](benchmark.md), [cotracker_report.md](cotracker_report.md).

| Test | What was varied | Result |
|---|---|---|
| Baseline diagnosis | CoTracker3, 32 points, window 16 / step 8 | 3D p95 27.8 / 55.8 / 126.6 mm. d3 tail comes from depth read on the wrong surface near the mask edge (170 mm p95 within 6 px of the edge) |
| RGB-depth alignment | Canny edge offset, 3 frames per recording | 3-8 px mean offset, worst on d2 frame 0 |
| Point-count sweep | 4-32 points, spread vs texture+spread, step 8 | Only 32 spread points met the 1 mm / 3 mm / 5% held criteria |
| Step sweep | Steps 8, 4, 2 at 10 Hz | Translation p95 on d1: 71.9 -> 22.1 -> 11.1 mm. Step 2 selected |
| Per-frame fallback | BootsTAPNext vs CoTracker3 step 2 | Better on d1 and d3, much worse on d2 (36.8 mm p95) |

Selected configuration at 10 Hz (32 spread points, step 2):

| Recording | Translation med / p95 (mm) | Rotation med / p95 (deg) | Held |
|---|---|---|---|
| d1 | 5.43 / 11.08 | 8.88 / 17.09 | 0% |
| d2 | 8.72 / 26.21 | 15.59 / 25.43 | 0% |
| d3 | 7.62 / 24.45 | 14.25 / 33.11 | 0% |

## Round 3 - pose benchmark

Details: [results/round3_summary.md](results/round3_summary.md). Settings: [configs/baseline_r2.yaml](configs/baseline_r2.yaml),
[configs/round3.yaml](configs/round3.yaml).

| Phase | Test | Result |
|---|---|---|
| 0 | Measurement audit: jitter on RGB-reviewed static windows | Pose-fit noise dominates on static frames. d3 last static window rotation p95 27.94 deg vs 2.55 deg for TrackEverything. No consistent single-pixel depth registration shift |
| 1 | Depth lifting variants (mask erosion, in-mask 5x5 median, residual gate) | In-mask median selected, but gains are small: d3 translation p95 24.45 -> 23.16 mm, d2 unchanged |
| 2 | RANSAC threshold 5 / 7.5 / 10 mm, tilt vs spin split | 10 mm kept. Tilt alone fails: p95 21.0 deg (d3), 21.9 deg (d2) |
| 3 | RTX 4090 paced timing | Blocked, only an RTX 4070 available |
| 4 | RoboTracker (causal adapter) vs CoTracker3 vs BootsTAPNext | 2D AJ 64.8 vs 55.1 on 20 RoboTrack-Bench clips. In the pose pipeline: better on d1 (8.4 mm p95), worse on d2 (29.5 mm, 53.4 deg) and d3 (53.6 mm, 86.1 deg) |
| 5 | Simulation on 50 RoboTrack-15M picks, error added stage by stage | Fit and filter are near-perfect on true 3D. With noisy depth the regular shape initializer gives a pose on only 3/50 clips; a known shape gives 49/50 with 8.0 mm / 9.1 deg p95 using tracker input |
| 6 | Expanded real recordings (8 total) | Same failure pattern. Held fits rise to 5.9% (d2/episode12) and 13.9% (d3/episode12) |
| 7 | Point count x step sweep | Pending on phases 3 and 4 coverage |

## Takeaways

- The bottleneck is depth lifting and the rigid fit, not 2D tracking. A better 2D tracker did not fix d2 or d3.
- Initializing from a known cup shape is the most promising change (phase 5).
- Whether spin about the cup axis matters to the policy is an open decision; tilt fails regardless.

## Reproduce

Setup and commands are in [README.md](README.md). Raw dumps (`bench.csv`, `phase1_diagnosis.json`,
`phase5_sim3d.json`) and debug images are regenerated locally and not tracked.
