# Phase 4 · RoboTracker candidate

RoboTrack source pinned at a731bd9f1fe4fe742929cf14c7b58300c19899c3.

[Run configuration and machine-readable results](phase4_robotracker.json)

The identical five-frame prefix produced bit-identical outputs when three future frames were replaced. [Causality check](phase4_causality.json)

The released evaluation uses a bidirectional temporal update within each window. The pose adapter encodes each arrival once, keeps the original seed frame as anchor, and refines the current frame with up to four observed target frames. It publishes only the current frame. It introduces zero frames of algorithmic lookahead. GPU processing delay requires paced replay.

RoboTrack-Bench uses the upstream metric implementation in TAP-Vid first mode. The RoboTracker scores use the official offline evaluation. CoTracker3 scores preserve its own online window and use each query’s first visible frame. The 42 separately distributed Ego-Exo4D videos are required for a full 307-clip result. [RoboTrack source and benchmark protocol](https://github.com/allenai/robotrack)

| Tracker | Subset | Clips | AJ | Position accuracy | Occlusion accuracy |
|---|---|---|---|---|---|
| robotracker | Evaluated public clips | 20 | 64.81 | 76.80 | 84.57 |
| robotracker | DROID Franka | 10 | 58.96 | 73.83 | 76.94 |
| cotracker3_step2 | Evaluated public clips | 20 | 55.06 | 69.89 | 80.28 |
| cotracker3_step2 | DROID Franka | 10 | 53.63 | 66.75 | 78.73 |

The published all-clip AJ is 63.40 for offline RoboTracker and 61.82 for online CoTracker3. The respective DROID AJ values are 63.16 and 61.76. [Published results](https://github.com/allenai/robotrack#4-evaluation-on-robotrack-bench)

Cup comparison uses the same queries, lifting and rigid-fit settings across trackers.

| Episode | Configuration | Hz | Split | Centroid med mm | Centroid p95 mm | Fixed model med mm | Fixed model p95 mm | Rotation med ° | Rotation p95 ° | Held % | Compared % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | CoTracker3 | 10 | all | 5.47 | 11.71 | 7.71 | 13.52 | 10.09 | 17.54 | 0.00 | 97.00 |
| d1 | CoTracker3 | 10 | static | 3.46 | 11.75 | 4.07 | 13.31 | 5.51 | 17.10 | 0.00 | 96.88 |
| d1 | CoTracker3 | 10 | moving | 6.20 | 10.55 | 7.71 | 11.82 | 9.18 | 15.63 | 0.00 | 100.00 |
| d1 | BootsTAPNext | 10 | all | 5.46 | 8.38 | 6.86 | 10.28 | 7.09 | 15.22 | 0.00 | 100.00 |
| d1 | BootsTAPNext | 10 | static | 5.04 | 8.00 | 5.32 | 9.90 | 6.47 | 15.58 | 0.00 | 100.00 |
| d1 | BootsTAPNext | 10 | moving | 5.52 | 9.12 | 7.26 | 10.33 | 7.86 | 13.93 | 0.00 | 100.00 |
| d1 | RoboTracker causal | 10 | all | 3.79 | 8.42 | 6.49 | 9.80 | 6.83 | 15.28 | 0.00 | 100.00 |
| d1 | RoboTracker causal | 10 | static | 2.82 | 5.01 | 3.78 | 9.19 | 4.80 | 16.30 | 0.00 | 100.00 |
| d1 | RoboTracker causal | 10 | moving | 6.27 | 10.55 | 7.14 | 11.84 | 7.21 | 12.89 | 0.00 | 100.00 |
| d2 | CoTracker3 | 10 | all | 8.72 | 26.21 | 13.75 | 27.58 | 15.59 | 25.43 | 0.00 | 97.32 |
| d2 | CoTracker3 | 10 | static | 6.98 | 9.63 | 13.28 | 15.81 | 19.88 | 26.52 | 0.00 | 96.88 |
| d2 | CoTracker3 | 10 | moving | 14.63 | 27.44 | 18.35 | 28.94 | 16.68 | 25.50 | 0.00 | 100.00 |
| d2 | BootsTAPNext | 10 | all | 21.32 | 35.81 | 27.79 | 41.07 | 23.80 | 44.95 | 0.00 | 100.00 |
| d2 | BootsTAPNext | 10 | static | 20.68 | 24.64 | 27.41 | 30.22 | 33.51 | 40.45 | 0.00 | 100.00 |
| d2 | BootsTAPNext | 10 | moving | 30.05 | 36.03 | 33.88 | 42.58 | 27.61 | 47.01 | 0.00 | 100.00 |
| d2 | RoboTracker causal | 10 | all | 11.98 | 29.47 | 13.69 | 33.39 | 14.63 | 53.38 | 1.79 | 100.00 |
| d2 | RoboTracker causal | 10 | static | 16.27 | 20.16 | 20.06 | 25.32 | 22.64 | 32.24 | 0.00 | 100.00 |
| d2 | RoboTracker causal | 10 | moving | 13.18 | 36.71 | 16.92 | 50.77 | 14.84 | 82.18 | 4.44 | 100.00 |
| d3 | CoTracker3 | 10 | all | 8.13 | 23.16 | 10.13 | 27.73 | 14.58 | 31.00 | 0.00 | 97.27 |
| d3 | CoTracker3 | 10 | static | 13.61 | 24.11 | 17.94 | 28.47 | 21.42 | 31.77 | 0.00 | 100.00 |
| d3 | CoTracker3 | 10 | moving | 9.06 | 15.04 | 11.64 | 17.31 | 14.10 | 22.33 | 0.00 | 100.00 |
| d3 | BootsTAPNext | 10 | all | 5.72 | 12.75 | 10.57 | 16.40 | 14.66 | 27.20 | 0.00 | 100.00 |
| d3 | BootsTAPNext | 10 | static | 8.03 | 11.25 | 13.00 | 15.44 | 19.69 | 23.75 | 0.00 | 100.00 |
| d3 | BootsTAPNext | 10 | moving | 5.76 | 13.61 | 11.27 | 16.20 | 15.55 | 28.40 | 0.00 | 100.00 |
| d3 | RoboTracker causal | 10 | all | 8.01 | 53.58 | 12.10 | 60.54 | 19.19 | 86.11 | 0.91 | 100.00 |
| d3 | RoboTracker causal | 10 | static | 14.35 | 50.14 | 22.11 | 62.16 | 26.12 | 123.99 | 3.85 | 100.00 |
| d3 | RoboTracker causal | 10 | moving | 9.51 | 57.00 | 12.72 | 61.27 | 19.77 | 50.90 | 0.00 | 100.00 |

RTX 4090 timing is pending.
