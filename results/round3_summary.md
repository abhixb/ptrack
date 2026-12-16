# Round 3 · Point-track pose benchmark

**NO-GO for robot use.** The tested configurations miss the original pose limits. The required RTX 4090 timing gate remains open. The final product sweep remains gated on the preceding phases.

The plan is worth using. RGB-reviewed static windows exposed estimator noise independently of the inter-tracker error. In d3’s last static interval, rotation jitter p95 was 27.94° for the baseline fit and 2.55° for TrackEverything. The same clips ruled out a transferable single-pixel registration shift under the tested rim model.

## Review configuration

Use 32 spread queries, CoTracker3 step 2 and a four-frame runtime window, the in-mask 5×5 median and a 10 mm RANSAC threshold for further evaluation. The fitted shape and filter retain the round-2 settings. The 16-frame value is the trained positional embedding length. Baseline configuration is in [baseline_r2.yaml](../configs/baseline_r2.yaml).

| Episode | Configuration | Hz | Split | Centroid med mm | Centroid p95 mm | Fixed model med mm | Fixed model p95 mm | Rotation med ° | Rotation p95 ° | Held % | Compared % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | baseline_r2 | 10 | all | 5.43 | 11.08 | 7.44 | 12.42 | 8.88 | 17.09 | 0.00 | 97.00 |
| d2 | baseline_r2 | 10 | all | 8.72 | 26.21 | 13.75 | 27.58 | 15.59 | 25.43 | 0.00 | 97.32 |
| d3 | baseline_r2 | 10 | all | 7.62 | 24.45 | 9.63 | 29.37 | 14.25 | 33.11 | 0.00 | 97.27 |
| d1 | CoTracker3 with in-mask depth median | 10 | all | 5.47 | 11.71 | 7.71 | 13.52 | 10.09 | 17.54 | 0.00 | 97.00 |
| d2 | CoTracker3 with in-mask depth median | 10 | all | 8.72 | 26.21 | 13.75 | 27.58 | 15.59 | 25.43 | 0.00 | 97.32 |
| d3 | CoTracker3 with in-mask depth median | 10 | all | 8.13 | 23.16 | 10.13 | 27.73 | 14.58 | 31.00 | 0.00 | 97.27 |

The original acceptance limits remain 5/15 mm median/p95 translation, 5/15° median/p95 rotation, and at most 5% held fits per episode. The fixed-model displacement column adds a comparison that includes motion of common geometry under the two rotations.

## RTX 4090 timing

CUDA exposed an RTX 4070. Sustained rate, dropped frames, latency, observation age and headroom on the RTX 4090 remain unmeasured.

## Decisions needed

- Keep full rotation for acceptance. The best d3 split was 21.01° tilt p95 and 23.72° spin p95. On d2 the corresponding values were 21.86° and 21.24°. Tilt p95 independently exceeds 15° on both.

- Decide whether the policy requires absolute cup orientation. A calibrated object-pose reference would test it independently of TrackEverything. Compare against recorded camera3 target captures if available.

- Secure RTX 4090 access for the paced gate and Ego-Exo4D access for the complete official 307-clip benchmark.

## Phase results

- [Phase 0](phase0_measurement.md) · Measured.
- [Phase 1](phase1_lifting.md) · Measured.
- [Phase 2](phase2_rotation.md) · Measured.
- [Phase 3](phase3_timing_4090.md) · See coverage and access limits.
- [Phase 4](phase4_robotracker.md) · See coverage and access limits.
- [Phase 5](phase5_sim3d.md) · See coverage and access limits.
- [Phase 6](phase6_episodes.md) · See coverage and access limits.
- [Phase 7](phase7_sweep.md) · See coverage and access limits.

RoboTrack-Bench scored 20 public clips with RoboTracker. The published complete comparison uses 307 clips. On noisy simulated depth with tracker queries, 3 clips produced a pose with the regular initializer, and 49 did with an oracle shape. The simulation covers 50 clips and uses sparse rendered-depth estimates. The expanded replay has measured 4 recordings. Its report includes episode-level bootstrap intervals.

## Remaining questions

- How much of the final-pose discrepancy comes from cup symmetry and how much is track or calibration bias?

- How stable are the lifting changes on new cup placements and grasps, especially when the gripper occludes d2?

- Can the selected configuration meet latency with live SAM 2.1 in the loop?
