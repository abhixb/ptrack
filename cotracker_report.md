# CoTracker3 and measured-depth cup benchmark

**NO-GO for robot use.** Acceptance requires passing the 4090 replay and pose checks on all three episodes.

The reconstruction uses camera3 from the first HDF5 member of each clutter archive. This selected `data/5/episode5.hdf5` for d1, d2 and d3. The round‑1 episode IDs and query coordinates were unavailable. Camera3 records at a median interval of 50.07 ms with `fx = 606.04` px and `fy = 605.97` px. The HDF5 reports inverse Brown–Conrady with five zero coefficients, so undistortion has no effect. [Dataset and camera3 schema](https://huggingface.co/datasets/mzxuan/real_world_data)

Quality runs used the local RTX 4070. The runner checks for an RTX 4090 before collecting throughput and latency. Blank CSV timing cells represent unmeasured values.

## Baseline diagnosis

CoTracker3 used 32 seeded cup points, a 16-frame online window and an 8-frame step. Each observation uses the first tracker estimate that includes it. Lifting reads the rounded center pixel and falls back to the valid 5×5 median for invalid center depth. The RGB prompts are manually checked first-frame boxes propagated causally by SAM 2.1. Sparse TrackEverything used the same query coordinates, recorded depth and fixed camera3 pose. Reference inference used FP32 with TF32 disabled and three refinement iterations. Gold point errors use visible TrackEverything outputs at a logit threshold of 0.5. [CoTracker source](https://github.com/facebookresearch/co-tracker/tree/82e02e8029753ad4ef13cf06be7f4fc5facdda4d) · [TrackEverything](https://arxiv.org/abs/2609.30222) · [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large)

| Episode | Frames | 2D med px | 2D p95 px | Lateral med mm | Signed depth med mm | \|Δz\| med mm | \|Δz\| p95 mm | 3D med mm | 3D p95 mm | 3D max mm | 5×5 replacements | Missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | 191 | 2.37 | 7.74 | 3.23 | -5.00 | 7.35 | 26.18 | 9.45 | 27.79 | 81.79 | 64 | 0 |
| d2 | 219 | 4.41 | 13.40 | 5.58 | -0.09 | 6.41 | 53.45 | 9.70 | 55.83 | 277.32 | 323 | 100 |
| d3 | 212 | 5.92 | 58.29 | 7.57 | -0.39 | 8.02 | 85.83 | 14.55 | 126.59 | 777.34 | 98 | 0 |

d1’s median absolute depth error was 2.3× its median lateral error.

d3’s tail also contains large image-plane disagreements. Its p95 lateral error was 74.1 mm and its p95 absolute depth error was 85.8 mm. Among 47 comparable invisible points, p95 absolute depth error was 614.5 mm.

d3’s p95 absolute depth error was 170.7 mm within 6 px of the mask edge and 69.6 mm deeper inside. High spread raised the median from 6.9 to 9.4 mm. The low-spread bin had the larger p95 of 118.1 mm, consistent with some wrong surfaces returning internally consistent depth.

The worst d3 point-frame was frame 14, point 17, with 777 mm 3D disagreement. CoTracker read depth at 1400 mm and gold put the point at 632 mm. The gold track is a model reference.

The plan supplied these historical round‑1 values. The original recordings and artifacts could not be matched to this reconstruction. Historical throughput and invalid counts are carried forward as reported.

| Episode | Historical FPS | 3D med mm | 3D p95 mm | 3D max mm | Reported invalid |
|---|---|---|---|---|---|
| d1 | 115.20 | 10.10 | 32.60 | 52 | 0 |
| d2 | 115.80 | 12.70 | 33.90 | 281 | 824 |
| d3 | 116.90 | 13.00 | 200.90 | 888 | 1669 |

Tag counts include point-frames with a valid lift and a visible gold point. Each table stratum conditions on one tag. The CSV also includes the static and moving splits, signed-depth distributions, and empty strata. Gold centroid speed defines motion at 3 mm per frame for five consecutive frames. Frames with insufficient gold observations are marked unknown.

| Episode | Stratum | Samples | 2D med px | 2D p95 px | Abs. depth med mm | Abs. depth p95 mm |
|---|---|---|---|---|---|---|
| d1 | visible | 5804 | 2.37 | 7.74 | 7.35 | 26.18 |
| d1 | interior_ge6px | 3092 | 2.74 | 8.19 | 5.79 | 27.51 |
| d1 | interior_lt6px | 2475 | 1.96 | 7.21 | 9.64 | 25.20 |
| d1 | outside | 237 | 3.98 | 6.27 | 9.04 | 20.32 |
| d1 | spread_le15mm | 3320 | 2.82 | 7.99 | 6.60 | 26.67 |
| d1 | spread_gt15mm | 2484 | 1.74 | 7.17 | 8.51 | 25.52 |
| d1 | replaced | 42 | 0.61 | 9.00 | 9.87 | 43.52 |
| d1 | not_replaced | 5762 | 2.38 | 7.73 | 7.33 | 26.11 |
| d2 | visible | 5209 | 4.41 | 13.40 | 6.41 | 53.45 |
| d2 | interior_ge6px | 4246 | 5.11 | 13.13 | 6.23 | 53.86 |
| d2 | interior_lt6px | 962 | 1.06 | 20.44 | 7.14 | 51.44 |
| d2 | outside | 1 | 2.03 | 2.03 | 3.05 | 3.05 |
| d2 | spread_le15mm | 3687 | 4.80 | 12.53 | 5.47 | 48.85 |
| d2 | spread_gt15mm | 1522 | 3.76 | 16.55 | 9.02 | 56.15 |
| d2 | replaced | 147 | 3.88 | 14.73 | 13.57 | 84.56 |
| d2 | not_replaced | 5062 | 4.46 | 13.22 | 6.24 | 51.41 |
| d3 | visible | 6009 | 5.80 | 58.48 | 8.04 | 85.28 |
| d3 | invisible | 47 | 13.23 | 23.95 | 6.80 | 614.53 |
| d3 | interior_ge6px | 3358 | 6.70 | 40.60 | 5.90 | 69.60 |
| d3 | interior_lt6px | 2142 | 1.86 | 118.36 | 9.67 | 170.74 |
| d3 | outside | 556 | 10.51 | 24.93 | 26.22 | 44.71 |
| d3 | spread_le15mm | 3129 | 6.39 | 65.08 | 6.94 | 118.14 |
| d3 | spread_gt15mm | 2927 | 4.74 | 45.13 | 9.36 | 58.43 |
| d3 | replaced | 91 | 2.83 | 25.11 | 19.90 | 121.77 |
| d3 | not_replaced | 5965 | 6.09 | 58.51 | 7.92 | 85.34 |

## RGB and depth alignment

Offsets are the mean nearest RGB Canny edge distance over valid-depth Canny edges. This image-wide check includes scene contours, texture and occlusions. [Alignment overlays](outputs/cotracker/alignment) · [d3 worst-point crops](outputs/cotracker/d3_worst)

| Episode | Frame | Mean offset px |
|---|---|---|
| d1 | 0 | 3.17 |
| d1 | 95 | 3.32 |
| d1 | 190 | 4.03 |
| d2 | 0 | 8.27 |
| d2 | 109 | 4.77 |
| d2 | 218 | 5.97 |
| d3 | 0 | 3.16 |
| d3 | 105 | 4.13 |
| d3 | 211 | 4.06 |

## Cumulative lifting and rigid fit

The fit freezes the first shape with at least 90% valid points, applies 200 three-point RANSAC samples at a 10 mm inlier threshold, then refits the inliers with Kabsch. Held frames include startup without a usable shape or pose. The final fit uses a 4 Hz base cutoff and beta 2.0 for the one-euro filter. The 1 Hz pilot used beta 0.5. Rigidity uses the first all-visible observation and its valid pair distances. It is blank when no such frame exists. The inlier ratio uses the number of points frozen into the reference as its denominator. Gold fit uses visible points in FP32 tracks without pose smoothing. Translation compares camera-space centroids of common reference points. Rotation compares orientation changes from the first common fit.

| Episode | Stage | Threshold | Pass % | Rigidity med mm | Raw 3D p95 mm | Inlier ratio | Held % | T med mm | T p95 mm | R med ° | R p95 ° |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | baseline | — | 100.00 | 4.53 | 27.79 | — | — | — | — | — | — |
| d1 | interior | 6 px | 100.00 | 4.84 | 30.27 | 0.73 | 0.00 | 4.44 | 9.63 | 7.51 | 15.14 |
| d1 | visibility | — | 100.00 | 4.84 | 30.27 | 0.73 | 0.00 | 4.44 | 9.63 | 7.51 | 15.14 |
| d1 | spread_gate | spread_mm=15 | 62.07 | 4.47 | 24.19 | 0.00 | 100.00 | — | — | — | — |
| d1 | spread_gate_retry | spread_mm=22.5 | 76.80 | 4.20 | 26.42 | 0.58 | 16.75 | 5.76 | 12.32 | 5.66 | 10.78 |
| d1 | temporal_gate | jump_mm=30 | 76.73 | 4.20 | 26.42 | 0.58 | 16.75 | 5.74 | 12.32 | 5.66 | 11.03 |
| d1 | mask_gate | mask_px=3 | 76.08 | 4.21 | 26.47 | 0.58 | 16.75 | 5.76 | 13.01 | 5.30 | 10.38 |
| d1 | rigid_fit_1hz | — | 76.08 | 4.21 | 26.47 | 0.58 | 16.75 | 11.23 | 27.72 | 4.48 | 9.21 |
| d1 | rigid_fit | — | 76.08 | 4.21 | 26.47 | 0.58 | 16.75 | 7.00 | 12.67 | 4.85 | 9.42 |
| d2 | baseline | — | 98.57 | 7.90 | 55.83 | — | — | — | — | — | — |
| d2 | interior | 6 px | 98.92 | 6.84 | 30.23 | 0.65 | 0.00 | 10.28 | 23.13 | 12.13 | 38.29 |
| d2 | visibility | — | 91.64 | 6.84 | 30.23 | 0.65 | 0.00 | 10.08 | 23.01 | 12.15 | 38.59 |
| d2 | spread_gate | spread_mm=15 | 67.07 | 5.31 | 25.20 | 0.36 | 46.58 | 12.56 | 20.24 | 10.04 | 43.93 |
| d2 | spread_gate_retry | spread_mm=22.5 | 76.98 | 5.95 | 25.57 | 0.65 | 0.00 | 10.52 | 24.15 | 12.48 | 38.75 |
| d2 | temporal_gate | jump_mm=30 | 76.64 | 5.95 | 25.30 | 0.65 | 0.00 | 10.41 | 24.13 | 12.48 | 38.62 |
| d2 | mask_gate | mask_px=3 | 76.64 | 5.95 | 25.30 | 0.65 | 0.00 | 10.41 | 24.13 | 12.48 | 38.62 |
| d2 | rigid_fit_1hz | — | 76.64 | 5.95 | 25.30 | 0.65 | 0.00 | 11.39 | 32.96 | 11.40 | 38.10 |
| d2 | rigid_fit | — | 76.64 | 5.95 | 25.30 | 0.65 | 0.00 | 10.56 | 22.99 | 12.22 | 38.88 |
| d3 | baseline | — | 100.00 | 7.70 | 126.59 | — | — | — | — | — | — |
| d3 | interior | 6 px | 100.00 | 2.77 | 41.37 | 0.82 | 0.00 | 6.68 | 20.06 | 17.33 | 45.57 |
| d3 | visibility | — | 100.00 | 2.77 | 41.37 | 0.82 | 0.00 | 6.68 | 20.06 | 17.33 | 45.57 |
| d3 | spread_gate | spread_mm=15 | 56.15 | 2.12 | 27.65 | 0.55 | 0.00 | 7.64 | 50.36 | 16.57 | 43.59 |
| d3 | temporal_gate | jump_mm=30 | 56.06 | 2.12 | 27.68 | 0.55 | 0.00 | 7.64 | 50.36 | 16.59 | 43.59 |
| d3 | mask_gate | mask_px=3 | 54.23 | 1.96 | 22.23 | 0.55 | 0.00 | 7.64 | 61.23 | 16.49 | 57.91 |
| d3 | rigid_fit_1hz | — | 54.23 | 1.96 | 22.23 | 0.55 | 0.00 | 14.38 | 47.29 | 15.37 | 47.22 |
| d3 | rigid_fit | — | 54.23 | 1.96 | 22.23 | 0.55 | 0.00 | 9.44 | 51.97 | 15.88 | 52.26 |

## Point count and query sampling

Spread uses farthest-point sampling. Texture uses Shi–Tomasi scores to retain the top 20% of pixels before farthest-point sampling. Both use cup interior candidates with valid seed depth. The gold sweep tracks the union of candidate query pixels once per episode, then matches by seed coordinate. The point-count rule requires all episodes to stay within 1 mm median and 3 mm p95 translation of the corresponding 32-point method, with at most 5% held frames.

| Episode | Sampling | N | Pass % | T med mm | T p95 mm | R med ° | R p95 ° | Held % | Inlier ratio |
|---|---|---|---|---|---|---|---|---|---|
| d1 | spread | 4 | 87.70 | 5.73 | 11.25 | 10.26 | 23.40 | 6.28 | 0.75 |
| d1 | spread | 8 | 81.61 | 7.00 | 11.93 | 7.53 | 17.33 | 7.85 | 0.61 |
| d1 | spread | 12 | 80.45 | 6.78 | 10.58 | 5.91 | 12.88 | 7.85 | 0.64 |
| d1 | spread | 16 | 81.35 | 6.60 | 10.38 | 5.63 | 11.94 | 7.85 | 0.65 |
| d1 | spread | 32 | 83.13 | 6.10 | 9.56 | 7.19 | 14.80 | 0.00 | 0.66 |
| d1 | texture | 4 | 78.14 | 6.26 | 24.72 | 18.74 | 44.79 | 20.42 | 0.61 |
| d1 | texture | 8 | 84.03 | 6.90 | 14.68 | 8.36 | 23.76 | 12.04 | 0.57 |
| d1 | texture | 12 | 80.93 | 6.55 | 18.82 | 7.21 | 20.99 | 12.04 | 0.58 |
| d1 | texture | 16 | 73.40 | 7.52 | 10.85 | 8.64 | 17.26 | 59.69 | 0.27 |
| d1 | texture | 32 | 64.32 | — | — | — | — | 100.00 | 0.00 |
| d2 | spread | 4 | 82.31 | 3.34 | 5.79 | 25.94 | 28.03 | 36.99 | 0.50 |
| d2 | spread | 8 | 79.97 | 13.13 | 61.04 | 21.06 | 104.49 | 3.20 | 0.53 |
| d2 | spread | 12 | 76.67 | 11.60 | 27.85 | 18.89 | 42.13 | 0.00 | 0.52 |
| d2 | spread | 16 | 78.34 | 10.08 | 30.85 | 15.72 | 25.79 | 0.00 | 0.54 |
| d2 | spread | 32 | 78.44 | 8.93 | 24.14 | 10.91 | 20.54 | 0.00 | 0.54 |
| d2 | texture | 4 | 58.11 | 12.65 | 15.81 | 20.61 | 25.95 | 68.95 | 0.27 |
| d2 | texture | 8 | 67.81 | 13.74 | 38.58 | 17.98 | 91.99 | 6.39 | 0.51 |
| d2 | texture | 12 | 59.06 | 10.23 | 22.30 | 16.73 | 36.65 | 5.02 | 0.45 |
| d2 | texture | 16 | 71.03 | 8.39 | 22.47 | 13.23 | 28.14 | 0.00 | 0.55 |
| d2 | texture | 32 | 69.19 | 9.34 | 27.82 | 15.17 | 61.38 | 0.00 | 0.50 |
| d3 | spread | 4 | 88.80 | 6.56 | 12.62 | 32.05 | 52.64 | 6.13 | 0.78 |
| d3 | spread | 8 | 85.79 | 7.55 | 11.71 | 10.47 | 19.19 | 3.30 | 0.73 |
| d3 | spread | 12 | 85.93 | 6.52 | 11.70 | 13.22 | 22.74 | 1.89 | 0.72 |
| d3 | spread | 16 | 84.67 | 7.16 | 12.24 | 12.85 | 24.34 | 1.89 | 0.68 |
| d3 | spread | 32 | 85.60 | 9.12 | 15.05 | 12.02 | 18.20 | 0.00 | 0.71 |
| d3 | texture | 4 | 89.62 | 9.21 | 16.12 | 10.26 | 63.43 | 9.91 | 0.74 |
| d3 | texture | 8 | 62.32 | 9.89 | 15.67 | 8.58 | 32.89 | 14.62 | 0.46 |
| d3 | texture | 12 | 88.48 | 10.15 | 16.62 | 7.99 | 25.13 | 0.00 | 0.76 |
| d3 | texture | 16 | 89.95 | 7.24 | 15.49 | 9.62 | 33.79 | 0.00 | 0.73 |
| d3 | texture | 32 | 86.85 | 8.29 | 30.77 | 13.82 | 40.81 | 1.89 | 0.68 |

The review configuration uses **32 spread points and step 2**. It met the point-count criteria.

Effective spread, jump and mask thresholds by episode were d1 22.5 mm / 30 mm / 3 px, d2 22.5 mm / 30 mm / 3 px, d3 22.5 mm / 30 mm / 3 px.

## Tracker cadence and paced replay

CoTracker3 ties step length to half its window. Steps 8, 4 and 2 use windows of 16, 8 and 4 frames with the trained time embedding interpolated by the model. Scheduled rows evaluate first-available poses and constant-velocity extrapolation from the two most recent successful fits. The prediction columns include only extrapolated frames. Paced latency measures the time until the tracker actually processes an observation. Observation age measures the capture time of the most recent successful pose at policy output.

| Episode | Tracker | Mode | Input Hz | Step | T med mm | T p95 mm | R med ° | R p95 ° | Held % | Predicted | Pred. T p95 mm | Hold T p95 mm on same frames | Capacity FPS | Drops | Latency p95 s | Age p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | CoTracker3 | scheduled | 20 | 8 | 8.21 | 32.88 | 11.89 | 31.45 | 0.00 | 153 | 34.92 | 60.63 | — | — | — | — |
| d1 | CoTracker3 | scheduled | 10 | 8 | 9.74 | 71.89 | 10.36 | 29.91 | 0.00 | 73 | 79.24 | 114.85 | — | — | — | — |
| d1 | CoTracker3 | scheduled | 20 | 4 | 6.10 | 14.99 | 9.25 | 18.15 | 0.00 | 137 | 16.45 | 31.79 | — | — | — | — |
| d1 | CoTracker3 | scheduled | 10 | 4 | 6.19 | 22.10 | 9.92 | 23.84 | 0.00 | 69 | 25.34 | 53.07 | — | — | — | — |
| d1 | CoTracker3 | scheduled | 20 | 2 | 6.05 | 10.53 | 7.36 | 19.87 | 0.00 | 93 | 11.50 | 19.69 | — | — | — | — |
| d1 | CoTracker3 | scheduled | 10 | 2 | 5.43 | 11.08 | 8.88 | 17.09 | 0.00 | 48 | 12.37 | 27.66 | — | — | — | — |
| d2 | CoTracker3 | scheduled | 20 | 8 | 12.27 | 33.96 | 15.72 | 35.10 | 0.00 | 177 | 36.12 | 59.38 | — | — | — | — |
| d2 | CoTracker3 | scheduled | 10 | 8 | 13.13 | 58.15 | 17.06 | 44.36 | 0.00 | 84 | 59.83 | 109.84 | — | — | — | — |
| d2 | CoTracker3 | scheduled | 20 | 4 | 9.39 | 24.56 | 12.45 | 21.47 | 0.00 | 158 | 25.00 | 35.95 | — | — | — | — |
| d2 | CoTracker3 | scheduled | 10 | 4 | 10.14 | 33.43 | 15.35 | 29.62 | 0.00 | 78 | 34.28 | 53.02 | — | — | — | — |
| d2 | CoTracker3 | scheduled | 20 | 2 | 8.51 | 23.55 | 13.05 | 22.03 | 0.00 | 107 | 23.46 | 28.44 | — | — | — | — |
| d2 | CoTracker3 | scheduled | 10 | 2 | 8.72 | 26.21 | 15.59 | 25.43 | 0.00 | 54 | 27.27 | 32.08 | — | — | — | — |
| d3 | CoTracker3 | scheduled | 20 | 8 | 9.68 | 26.93 | 12.93 | 46.33 | 0.00 | 171 | 27.59 | 57.05 | — | — | — | — |
| d3 | CoTracker3 | scheduled | 10 | 8 | 14.20 | 70.03 | 25.37 | 82.69 | 0.00 | 82 | 72.67 | 83.54 | — | — | — | — |
| d3 | CoTracker3 | scheduled | 20 | 4 | 9.11 | 19.15 | 11.94 | 29.75 | 0.00 | 153 | 19.41 | 31.93 | — | — | — | — |
| d3 | CoTracker3 | scheduled | 10 | 4 | 8.41 | 18.20 | 11.95 | 37.02 | 0.00 | 76 | 22.29 | 56.13 | — | — | — | — |
| d3 | CoTracker3 | scheduled | 20 | 2 | 8.03 | 16.84 | 13.25 | 32.44 | 0.00 | 104 | 17.94 | 20.62 | — | — | — | — |
| d3 | CoTracker3 | scheduled | 10 | 2 | 7.62 | 24.45 | 14.25 | 33.11 | 0.00 | 53 | 24.59 | 31.59 | — | — | — | — |
| d1 | BootsTAPNext | scheduled | 10 | 1 | 5.40 | 8.04 | 7.09 | 14.43 | 0.00 | 0 | — | — | — | — | — | — |
| d1 | BootsTAPNext | scheduled | 20 | 1 | 5.01 | 8.90 | 5.80 | 13.96 | 0.00 | 0 | — | — | — | — | — | — |
| d2 | BootsTAPNext | scheduled | 10 | 1 | 22.29 | 36.81 | 23.80 | 40.48 | 0.00 | 0 | — | — | — | — | — | — |
| d2 | BootsTAPNext | scheduled | 20 | 1 | 18.40 | 34.43 | 18.12 | 29.57 | 0.00 | 0 | — | — | — | — | — | — |
| d3 | BootsTAPNext | scheduled | 10 | 1 | 5.72 | 11.96 | 14.66 | 26.72 | 0.00 | 0 | — | — | — | — | — | — |
| d3 | BootsTAPNext | scheduled | 20 | 1 | 5.45 | 10.63 | 14.35 | 23.91 | 0.00 | 0 | — | — | — | — | — | — |

## Review configuration by phase at 10 Hz

| Episode | Phase | Frames | Compared | T med mm | T p95 mm | R med ° | R p95 ° | Held % | Latency p95 s | Age p95 s |
|---|---|---|---|---|---|---|---|---|---|---|
| d1 | static | 76 | 73 | 4.34 | 9.94 | 7.80 | 17.71 | 0.00 | — | — |
| d1 | moving | 24 | 24 | 7.85 | 12.67 | 12.25 | 15.08 | 0.00 | — | — |
| d2 | static | 89 | 86 | 8.01 | 26.56 | 15.86 | 25.86 | 0.00 | — | — |
| d2 | moving | 23 | 23 | 12.60 | 19.03 | 15.43 | 23.56 | 0.00 | — | — |
| d3 | static | 79 | 76 | 6.14 | 25.00 | 14.62 | 33.35 | 0.00 | — | — |
| d3 | moving | 31 | 31 | 9.06 | 18.47 | 13.80 | 25.99 | 0.00 | — | — |

BootsTAPNext used one frame per recurrent update with the same depth gates and rigid fit. Its public code and checkpoint are Apache 2.0. [BootsTAPNext release and license](https://huggingface.co/google/tapnet)

## Artifacts and reproduction

[Benchmark CSV](bench.csv) · [Configuration](configs/realtime_cotracker.yaml) · [d3 overlay](outputs/cotracker/d3_overlay.mp4)

The CSV includes episode, phase, and diagnostic tag columns. The `tag=all` rows contain aggregate stage metrics. The report and CSV carry the reconstructed measurements.

Setup commands and checkpoint pins are in [README.md](README.md).
