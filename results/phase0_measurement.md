# Phase 0 · Measurement audit

Measured on the reconstructed episodes.

[Run configuration and machine-readable results](phase0_measurement.json)

The measured round-2 baseline used a four-frame runtime window at step 2. The 16-frame value describes the trained positional embedding. The baseline preserves the prior runner and its reported scores.

Static intervals were reviewed from RGB before scoring. Translation jitter is distance from the interval mean. Rotation jitter is geodesic distance from the mean orientation. SD is sample standard deviation of those distances. The jitter uses successful fits.

| Episode | RGB frames | Series | Samples | T SD mm | T p95 mm | R SD ° | R p95 ° | Held % |
|---|---|---|---|---|---|---|---|---|
| d1 | 4–39 | TrackEverything reference | 36 | 0.23 | 0.66 | 0.12 | 0.37 | 0.00 |
| d1 | 4–39 | CoTracker3 fit | 36 | 0.48 | 1.63 | 0.81 | 3.34 | 0.00 |
| d1 | 164–190 | TrackEverything reference | 27 | 0.12 | 0.53 | 0.33 | 1.13 | 0.00 |
| d1 | 164–190 | CoTracker3 fit | 27 | 1.61 | 6.18 | 2.66 | 10.38 | 0.00 |
| d2 | 4–25 | TrackEverything reference | 22 | 0.03 | 0.29 | 0.02 | 0.16 | 0.00 |
| d2 | 4–25 | CoTracker3 fit | 22 | 0.30 | 1.21 | 0.70 | 2.70 | 0.00 |
| d2 | 177–218 | TrackEverything reference | 42 | 0.44 | 1.31 | 0.37 | 1.18 | 0.00 |
| d2 | 177–218 | CoTracker3 fit | 42 | 0.91 | 3.21 | 1.23 | 4.99 | 0.00 |
| d3 | 23–47 | TrackEverything reference | 25 | 0.08 | 0.37 | 0.03 | 0.13 | 0.00 |
| d3 | 23–47 | CoTracker3 fit | 25 | 1.21 | 4.38 | 1.41 | 5.45 | 0.00 |
| d3 | 185–211 | TrackEverything reference | 27 | 0.40 | 1.76 | 0.76 | 2.55 | 0.00 |
| d3 | 185–211 | CoTracker3 fit | 27 | 2.61 | 9.37 | 9.44 | 27.94 | 0.00 |

The fixed-model metric reports RMS displacement of the same centered model points under both poses. It includes rotation-induced point displacement. The original centroid metric is shown alongside it.

| Episode | Configuration | Hz | Split | Centroid med mm | Centroid p95 mm | Fixed model med mm | Fixed model p95 mm | Rotation med ° | Rotation p95 ° | Held % | Compared % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | baseline_r2 | 20 | all | 6.05 | 10.53 | 7.69 | 13.34 | 7.36 | 19.87 | 0.00 | 98.43 |
| d1 | baseline_r2 | 20 | static | 3.87 | 7.70 | 4.33 | 14.45 | 3.67 | 23.19 | 0.00 | 100.00 |
| d1 | baseline_r2 | 20 | moving | 7.09 | 11.21 | 8.06 | 12.87 | 7.42 | 14.85 | 0.00 | 100.00 |
| d1 | baseline_r2 | 10 | all | 5.43 | 11.08 | 7.44 | 12.42 | 8.88 | 17.09 | 0.00 | 97.00 |
| d1 | baseline_r2 | 10 | static | 3.46 | 10.24 | 4.07 | 11.57 | 5.51 | 15.99 | 0.00 | 96.88 |
| d1 | baseline_r2 | 10 | moving | 5.48 | 10.55 | 7.44 | 11.82 | 8.91 | 14.94 | 0.00 | 100.00 |
| d2 | baseline_r2 | 20 | all | 8.51 | 23.55 | 11.77 | 24.73 | 13.05 | 22.03 | 0.00 | 98.63 |
| d2 | baseline_r2 | 20 | static | 6.21 | 9.88 | 9.60 | 13.50 | 15.04 | 20.50 | 0.00 | 100.00 |
| d2 | baseline_r2 | 20 | moving | 14.24 | 25.89 | 16.77 | 26.81 | 14.44 | 24.02 | 0.00 | 100.00 |
| d2 | baseline_r2 | 10 | all | 8.72 | 26.21 | 13.75 | 27.58 | 15.59 | 25.43 | 0.00 | 97.32 |
| d2 | baseline_r2 | 10 | static | 6.98 | 9.63 | 13.28 | 15.81 | 19.88 | 26.52 | 0.00 | 96.88 |
| d2 | baseline_r2 | 10 | moving | 14.63 | 27.44 | 18.35 | 28.94 | 16.68 | 25.50 | 0.00 | 100.00 |
| d3 | baseline_r2 | 20 | all | 8.03 | 16.84 | 10.69 | 19.04 | 13.25 | 32.44 | 0.00 | 98.58 |
| d3 | baseline_r2 | 20 | static | 6.02 | 18.88 | 8.81 | 20.00 | 14.04 | 35.26 | 0.00 | 100.00 |
| d3 | baseline_r2 | 20 | moving | 9.80 | 17.37 | 11.59 | 18.00 | 12.96 | 21.45 | 0.00 | 100.00 |
| d3 | baseline_r2 | 10 | all | 7.62 | 24.45 | 9.63 | 29.37 | 14.25 | 33.11 | 0.00 | 97.27 |
| d3 | baseline_r2 | 10 | static | 8.36 | 27.47 | 10.14 | 32.75 | 17.99 | 44.96 | 0.00 | 100.00 |
| d3 | baseline_r2 | 10 | moving | 9.06 | 15.04 | 11.64 | 17.31 | 14.10 | 22.33 | 0.00 | 100.00 |

Registration uses nearest RGB edges in cup and bowl rim neighborhoods. Each shift minimizes a clipped edge-distance loss. The held-out check requires a consistent shift and an improvement of at least 0.25 px for both rims across the three held-out episodes.

| Episode | Frame | Rim | Mean px | p95 px | dx | dy | Fit gain px |
|---|---|---|---|---|---|---|---|
| d1 | 4 | cup | 5.67 | 13.74 | -1 | -3 | 0.07 |
| d1 | 4 | bowl | 2.17 | 5.66 | 0 | 2 | 0.26 |
| d1 | 17 | cup | 4.37 | 10.63 | -1 | -6 | 0.64 |
| d1 | 17 | bowl | 2.75 | 6.33 | 0 | 1 | 0.03 |
| d1 | 30 | cup | 5.39 | 14.77 | -1 | 1 | 0.10 |
| d1 | 30 | bowl | 2.60 | 5.83 | 0 | 1 | 0.07 |
| d2 | 3 | cup | 2.31 | 5.00 | -1 | 1 | 0.14 |
| d2 | 3 | bowl | 1.90 | 6.66 | 6 | 0 | 0.85 |
| d2 | 12 | cup | 2.83 | 5.62 | -1 | 3 | 0.24 |
| d2 | 12 | bowl | 1.74 | 6.44 | 6 | 0 | 0.74 |
| d2 | 22 | cup | 1.51 | 3.67 | 0 | 2 | 0.22 |
| d2 | 22 | bowl | 3.32 | 8.02 | 6 | 0 | 1.48 |
| d3 | 24 | cup | 6.15 | 14.32 | 0 | -6 | 0.33 |
| d3 | 24 | bowl | 2.44 | 5.97 | -1 | 0 | 0.03 |
| d3 | 36 | cup | 4.61 | 10.29 | -3 | -2 | 1.16 |
| d3 | 36 | bowl | 2.31 | 5.66 | 2 | 1 | 0.10 |
| d3 | 45 | cup | 8.23 | 14.40 | -1 | -6 | 0.44 |
| d3 | 45 | bowl | 1.82 | 4.44 | -2 | -1 | 0.14 |

| Held-out episode | Rim | Proposed shift | Held-out gain px |
|---|---|---|---|
| d1 | cup | (0, 1) | -0.05 |
| d1 | bowl | (0, 1) | 0.10 |
| d2 | cup | (-1, 0) | 0.05 |
| d2 | bowl | (-1, 0) | -0.22 |
| d3 | cup | (0, 1) | -0.06 |
| d3 | bowl | (0, 1) | -0.08 |

Phase 1 registration correction is unselected. The edge-distance measurement combines registration, occlusion and rim-edge ambiguity.

All three HDF5 calibration groups and their embedded source JSON report inverse Brown–Conrady and five zero coefficients for serial 233722072756. Zeros are plausible for rectified depth and some RealSense RGB models. The exact camera model and RGB rectification state remain unverified. [RealSense projection documentation](https://dev.realsenseai.com/docs/projection-texture-mapping-and-occlusion-with-intel-realsense-depth-cameras/)
