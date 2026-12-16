# Phase 5 · True-3D simulation experiment

Measured 50 third-person picks.

[Run configuration and machine-readable results](phase5_sim3d.json)

[Subset file list and exclusions](phase5_subset.json) · [Selected-body contact sheet](phase5_selected_bodies.jpg)

Each selected body starts stationary and lifts predominantly upward. Its semantic category is unverified because the release provides numeric body IDs. World-to-camera pose is recovered with PnP and validated via reprojection across the clip. The reference rigid poses come from the corresponding simulator 3D points.

Depth is derived from frontmost visible track samples and nearest-pixel filling within 8 px. The body mask uses a hull of its visible projected points. Sparse simulated objects use 8–32 seeds at least 2 px inside the hull, using the same queries in every stage for that clip. Noise uses the robust SD of static real depth samples and draws signed mixed-surface offsets from the real edge-depth residual tail.

True 3D isolates fit/filter error. True 2D with clean depth adds lifting. The noisy group adds sensor errors, and the two tracker groups expose sensitivity to 2D prediction.

The pipeline rows include the regular initialization requirement. Known-shape rows initialize directly from simulator geometry to isolate the later fitting stage. Only episodes with a pose contribute to pose quantiles. The episode count and held-fit columns show the coverage loss.

| Initialization | Stage | Split | Episodes | Episodes with pose | Median episode point p95 mm | Median episode T med mm | Median episode T p95 mm | Median episode model p95 mm | Median episode R med ° | Median episode R p95 ° | Median episode held % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pipeline | true_3d | all | 50 | 50 | 0.00 | 0.00 | 3.07 | 3.08 | 0.00 | 0.19 | 0.00 |
| pipeline | true_3d | static | 50 | 50 | 0.00 | 0.00 | 0.33 | 0.41 | 0.00 | 0.08 | 0.00 |
| pipeline | true_3d | moving | 50 | 50 | 0.00 | 2.92 | 3.25 | 3.27 | 0.08 | 0.26 | 0.00 |
| known_shape | true_3d | all | 50 | 50 | 0.00 | 0.00 | 3.07 | 3.08 | 0.00 | 0.19 | 0.00 |
| known_shape | true_3d | static | 50 | 50 | 0.00 | 0.00 | 0.33 | 0.41 | 0.00 | 0.08 | 0.00 |
| known_shape | true_3d | moving | 50 | 50 | 0.00 | 2.92 | 3.25 | 3.27 | 0.08 | 0.26 | 0.00 |
| pipeline | true_2d_clean_depth | all | 50 | 16 | 1.90 | 0.16 | 3.14 | 3.14 | 0.03 | 0.93 | 100.00 |
| pipeline | true_2d_clean_depth | static | 50 | 16 | 1.73 | 0.13 | 0.69 | 0.83 | 0.00 | 0.77 | 100.00 |
| pipeline | true_2d_clean_depth | moving | 50 | 16 | 2.10 | 2.97 | 3.31 | 3.32 | 0.58 | 1.18 | 100.00 |
| known_shape | true_2d_clean_depth | all | 50 | 50 | 1.90 | 0.17 | 3.12 | 3.15 | 0.06 | 1.14 | 0.00 |
| known_shape | true_2d_clean_depth | static | 50 | 50 | 1.73 | 0.15 | 0.60 | 0.89 | 0.00 | 0.63 | 0.00 |
| known_shape | true_2d_clean_depth | moving | 50 | 50 | 2.10 | 2.93 | 3.32 | 3.38 | 0.51 | 1.45 | 0.00 |
| pipeline | true_2d_noisy_depth | all | 50 | 3 | 2.71 | 0.81 | 4.44 | 5.67 | 3.12 | 17.30 | 100.00 |
| pipeline | true_2d_noisy_depth | static | 50 | 3 | 2.64 | 0.56 | 1.48 | 3.46 | 2.91 | 13.28 | 100.00 |
| pipeline | true_2d_noisy_depth | moving | 50 | 3 | 2.81 | 3.44 | 5.31 | 16.60 | 5.76 | 22.55 | 100.00 |
| known_shape | true_2d_noisy_depth | all | 50 | 50 | 2.71 | 0.57 | 3.35 | 3.63 | 1.36 | 3.17 | 0.00 |
| known_shape | true_2d_noisy_depth | static | 50 | 50 | 2.64 | 0.43 | 1.15 | 1.81 | 1.28 | 3.16 | 0.00 |
| known_shape | true_2d_noisy_depth | moving | 50 | 50 | 2.81 | 3.09 | 3.61 | 4.07 | 1.69 | 4.42 | 0.00 |
| pipeline | tracker_2d_clean_depth | all | 50 | 16 | 9.80 | 1.54 | 8.75 | 9.68 | 1.18 | 6.91 | 100.00 |
| pipeline | tracker_2d_clean_depth | static | 50 | 16 | 4.76 | 0.96 | 4.71 | 5.53 | 0.90 | 3.18 | 100.00 |
| pipeline | tracker_2d_clean_depth | moving | 50 | 16 | 15.39 | 7.62 | 9.17 | 9.85 | 4.72 | 7.42 | 100.00 |
| known_shape | tracker_2d_clean_depth | all | 50 | 50 | 9.80 | 1.13 | 6.51 | 7.84 | 0.65 | 5.46 | 0.00 |
| known_shape | tracker_2d_clean_depth | static | 50 | 50 | 4.76 | 0.84 | 2.47 | 2.85 | 0.32 | 2.47 | 0.00 |
| known_shape | tracker_2d_clean_depth | moving | 50 | 50 | 15.39 | 5.40 | 7.98 | 8.54 | 3.98 | 6.99 | 0.00 |
| pipeline | tracker_2d_noisy_depth | all | 50 | 3 | 9.16 | 2.15 | 27.74 | 35.62 | 4.95 | 37.50 | 100.00 |
| pipeline | tracker_2d_noisy_depth | static | 50 | 3 | 4.60 | 1.47 | 3.61 | 8.80 | 3.66 | 23.27 | 100.00 |
| pipeline | tracker_2d_noisy_depth | moving | 50 | 3 | 12.24 | 15.82 | 29.01 | 36.30 | 23.21 | 49.50 | 100.00 |
| known_shape | tracker_2d_noisy_depth | all | 50 | 49 | 9.16 | 1.38 | 7.99 | 10.17 | 2.01 | 9.08 | 0.40 |
| known_shape | tracker_2d_noisy_depth | static | 50 | 49 | 4.60 | 0.99 | 3.26 | 4.56 | 1.51 | 4.83 | 0.00 |
| known_shape | tracker_2d_noisy_depth | moving | 50 | 49 | 12.24 | 5.86 | 8.39 | 11.89 | 4.35 | 10.80 | 0.00 |

[RoboTrack-15M coordinate definitions and limitations](https://huggingface.co/datasets/allenai/RoboTrack-15M)
