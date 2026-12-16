# Point-track benchmark handoff

**NO-GO for robot use.** Every episode missed at least one pose target in the 10 Hz quality replay. The selected CoTracker3 configuration used 32 spread queries and step 2, with zero held fits on all three recordings. RTX 4090 throughput, dropped frames, latency, and observation age remain unmeasured.

## Benchmark setup

- **Task** `mzxuan/real_world_data`, `put_cup_in_bowl`, camera3 RGB-D. The reconstruction used `data/5/episode5.hdf5` from each of `d1`, `d2`, and `d3` with 191, 219, and 212 frames at about 20 Hz. The original round-1 episode IDs and query seeds were unavailable.
- **Reference** Sparse FP32 TrackEverything fits using the same query coordinates, measured depth, recorded intrinsics, and a fixed camera pose. Translation compares common-point centroids in camera space. Rotation compares orientation changes from the first common fit.
- **Review pipeline** Causal CoTracker3, measured depth, and SAM 2.1 cup masks. Seed queries at least 6 px inside the mask and gate by tracker visibility. Lift with a 5×5 median, reject spread above 22.5 mm, reject jumps above 30 mm within 0.2 s, and allow a 3 px mask dilation. The spread value is the prescribed retry from 15 mm. Camera3 reports five zero distortion coefficients.
- **Pose fit** Initialize the shape when at least 90% of queries pass. Run 200 three-point RANSAC samples with a 10 mm inlier threshold, refit with Kabsch, then apply a one-euro filter with a 4 Hz base cutoff and beta 2. Hold the previous pose when the fit lacks enough non-collinear inliers.
- **Replay** Quality runs used an RTX 4070. The 10 and 20 Hz scheduled replays score the first estimates available under the causal window schedule, with constant-velocity extrapolation between updates. The historical 115–117 FPS figures come from the earlier round-1 run.

## Point-count sweep

Both samplers were tested at step 8 with a 16-frame window. Spread uses farthest-point sampling. Texture + spread applies the same sampler to the top 20% of interior pixels by Shi–Tomasi score. Each cell reports **translation p95 in mm / held-fit percent**.

| Sampler | Points | d1 | d2 | d3 |
|---|---:|---:|---:|---:|
| Spread | 4 | 11.25 / 6.28% | 5.79 / 36.99% | 12.62 / 6.13% |
| Spread | 8 | 11.93 / 7.85% | 61.04 / 3.20% | 11.71 / 3.30% |
| Spread | 12 | 10.58 / 7.85% | 27.85 / 0% | 11.70 / 1.89% |
| Spread | 16 | 10.38 / 7.85% | 30.85 / 0% | 12.24 / 1.89% |
| Spread | 32 | 9.56 / 0% | 24.14 / 0% | 15.05 / 0% |
| Texture + spread | 4 | 24.72 / 20.42% | 15.81 / 68.95% | 16.12 / 9.91% |
| Texture + spread | 8 | 14.68 / 12.04% | 38.58 / 6.39% | 15.67 / 14.62% |
| Texture + spread | 12 | 18.82 / 12.04% | 22.30 / 5.02% | 16.62 / 0% |
| Texture + spread | 16 | 10.85 / 59.69% | 22.47 / 0% | 15.49 / 0% |
| Texture + spread | 32 | — / 100% | 27.82 / 0% | 30.77 / 1.89% |

The count had to stay within 1 mm median and 3 mm p95 translation of the corresponding 32-point sampler on every episode, with at most 5% held fits. **32 spread points was the only tested configuration to qualify.** Every smaller spread set exceeded 5% held fits on d1. Steps 4 and 2 were evaluated with 32 spread queries. The joint sweep of smaller point sets and shorter steps is still open.

## Selected tracker and causal comparison at 10 Hz

| Tracker | Episode | Translation median / p95 (mm) | Rotation median / p95 (°) | Held fits |
|---|---|---:|---:|---:|
| CoTracker3, step 2 | d1 | 5.43 / 11.08 | 8.88 / 17.09 | 0% |
| CoTracker3, step 2 | d2 | 8.72 / 26.21 | 15.59 / 25.43 | 0% |
| CoTracker3, step 2 | d3 | 7.62 / 24.45 | 14.25 / 33.11 | 0% |
| Per-frame BootsTAPNext | d1 | 5.40 / 8.04 | 7.09 / 14.43 | 0% |
| Per-frame BootsTAPNext | d2 | 22.29 / 36.81 | 23.80 / 40.48 | 0% |
| Per-frame BootsTAPNext | d3 | 5.72 / 11.96 | 14.66 / 26.72 | 0% |
| **Acceptance target** | **Every episode** | **≤5 / ≤15** | **≤5 / ≤15** | **≤5%** |

At 10 Hz, CoTracker3 translation p95 for steps 8 → 4 → 2 was **71.89 → 22.10 → 11.08 mm** on d1, **58.15 → 33.43 → 26.21 mm** on d2, and **70.03 → 18.20 → 24.45 mm** on d3. Step 2 had the lowest worst-episode translation p95 among the tested CoTracker3 steps. Zero held fits refers to the rigid fit. Policy output still uses older observations between tracker updates.

## Baseline error diagnosis

| Episode | 2D median / p95 (px) | Absolute depth median / p95 (mm) | Raw 3D median / p95 (mm) |
|---|---:|---:|---:|
| d1 | 2.37 / 7.74 | 7.35 / 26.18 | 9.45 / 27.79 |
| d2 | 4.41 / 13.40 | 6.41 / 53.45 | 9.70 / 55.83 |
| d3 | 5.92 / 58.29 | 8.02 / 85.83 | 14.55 / 126.59 |

d3 had substantial errors in both the image plane and depth. Absolute depth p95 was 170.7 mm within 6 px of the cup-mask edge and 69.6 mm farther inside. Low-spread patches still had a depth p95 of 118.1 mm. These results are consistent with some reads landing on the wrong surface even when local depth is consistent.

## Open benchmark checks

1. Cross the smaller point sets with steps 2 and 4. Compare each with 32 spread queries at the same step. Preserve static and moving splits and review d2 independently.
2. Run paced replay on the RTX 4090. At 10 Hz every episode must sustain the input rate with zero drops and meet both p95 timing limits of 0.30 s for frame-to-output latency and observation age. The runner also measures 20 Hz replay.

```bash
.venv/bin/python scripts/bench_cotracker.py evaluate --pace-4090
```

Repository artifacts include the [full report](cotracker_report.md), [raw benchmark CSV](bench.csv), [configuration](configs/realtime_cotracker.yaml), [d3 overlay](outputs/cotracker/d3_overlay.mp4), and [setup instructions](README.md). CSV rows with `stage=point_sweep`, `phase=all`, and `tag=all` give the point-count aggregates. Rows with `stage=scheduled` give quality replay results. Historical round-1 rows are labeled `round1_historical`.
