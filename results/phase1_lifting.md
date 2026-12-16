# Phase 1 · Depth lifting

The measured Phase 1 pose candidate was **patch_in_mask=True**.

[Run configuration and machine-readable results](phase1_lifting.json)

The raw diagnosis preceded full pose replay. Depth and 3D errors require a valid lift. Coverage reports the comparable proportion. Pose fits were run for the shortlist and baseline.

Candidates were ranked by mean clipped 3D error with missing lifts charged the baseline p95 for that episode. The pose shortlist includes the combined trial. The residual gate uses the previous successful fit as a depth prior.

[Raw diagnosis with static and moving splits and all mask regions](phase1_diagnosis.json)

| Episode | Configuration | Region | Coverage % | 2D med px | 2D p95 px | Depth med mm | Depth p95 mm | 3D med mm | 3D p95 mm |
|---|---|---|---|---|---|---|---|---|---|
| d1 | baseline_r2 | all | 78.76 | 3.06 | 11.60 | 4.53 | 23.89 | 7.44 | 25.72 |
| d1 | baseline_r2 | edge | 75.13 | 2.53 | 10.13 | 5.36 | 29.63 | 6.72 | 31.47 |
| d1 | baseline_r2 | interior | 80.25 | 3.11 | 11.87 | 4.47 | 22.73 | 7.50 | 24.68 |
| d2 | baseline_r2 | all | 84.21 | 5.38 | 14.11 | 5.36 | 20.88 | 9.36 | 25.91 |
| d2 | baseline_r2 | edge | 81.04 | 1.59 | 10.37 | 6.17 | 20.23 | 7.73 | 22.32 |
| d2 | baseline_r2 | interior | 84.46 | 5.66 | 14.24 | 5.31 | 20.90 | 9.45 | 26.07 |
| d3 | baseline_r2 | all | 82.03 | 3.66 | 15.26 | 6.19 | 22.26 | 10.09 | 27.76 |
| d3 | baseline_r2 | edge | 55.10 | 7.62 | 14.92 | 7.04 | 41.90 | 12.74 | 43.76 |
| d3 | baseline_r2 | interior | 91.44 | 2.58 | 14.99 | 6.05 | 20.89 | 9.77 | 26.49 |
| d1 | mask_mode=0 | all | 78.34 | 3.06 | 11.60 | 4.51 | 23.94 | 7.43 | 25.75 |
| d1 | mask_mode=0 | edge | 71.66 | 2.53 | 10.13 | 5.24 | 30.12 | 6.55 | 31.92 |
| d1 | mask_mode=0 | interior | 80.25 | 3.11 | 11.87 | 4.47 | 22.73 | 7.50 | 24.68 |
| d2 | mask_mode=0 | all | 84.21 | 5.38 | 14.11 | 5.36 | 20.88 | 9.36 | 25.91 |
| d2 | mask_mode=0 | edge | 81.04 | 1.59 | 10.37 | 6.17 | 20.23 | 7.73 | 22.32 |
| d2 | mask_mode=0 | interior | 84.46 | 5.66 | 14.24 | 5.31 | 20.90 | 9.45 | 26.07 |
| d3 | mask_mode=0 | all | 81.00 | 3.66 | 15.26 | 6.05 | 20.80 | 9.93 | 26.06 |
| d3 | mask_mode=0 | edge | 48.37 | 7.62 | 14.92 | 5.98 | 19.85 | 11.66 | 23.75 |
| d3 | mask_mode=0 | interior | 91.44 | 2.58 | 14.99 | 6.05 | 20.89 | 9.77 | 26.49 |
| d1 | mask_mode=2 | all | 78.15 | 3.06 | 11.60 | 4.51 | 23.80 | 7.41 | 25.59 |
| d1 | mask_mode=2 | edge | 70.19 | 2.53 | 10.13 | 4.97 | 29.61 | 6.45 | 31.81 |
| d1 | mask_mode=2 | interior | 80.25 | 3.11 | 11.87 | 4.47 | 22.73 | 7.50 | 24.68 |
| d2 | mask_mode=2 | all | 84.19 | 5.38 | 14.11 | 5.36 | 20.83 | 9.35 | 25.90 |
| d2 | mask_mode=2 | edge | 80.78 | 1.59 | 10.37 | 6.09 | 20.08 | 7.69 | 22.20 |
| d2 | mask_mode=2 | interior | 84.46 | 5.66 | 14.24 | 5.31 | 20.90 | 9.45 | 26.07 |
| d3 | mask_mode=2 | all | 80.22 | 3.66 | 15.26 | 6.01 | 20.62 | 9.83 | 25.95 |
| d3 | mask_mode=2 | edge | 43.27 | 7.62 | 14.92 | 5.48 | 16.52 | 11.04 | 21.66 |
| d3 | mask_mode=2 | interior | 91.44 | 2.58 | 14.99 | 6.05 | 20.89 | 9.77 | 26.49 |
| d1 | mask_mode=4 | all | 77.15 | 3.06 | 11.60 | 4.47 | 23.22 | 7.35 | 25.23 |
| d1 | mask_mode=4 | edge | 62.03 | 2.53 | 10.13 | 4.57 | 29.47 | 5.78 | 30.73 |
| d1 | mask_mode=4 | interior | 80.25 | 3.11 | 11.87 | 4.47 | 22.73 | 7.50 | 24.68 |
| d2 | mask_mode=4 | all | 83.88 | 5.38 | 14.11 | 5.33 | 20.88 | 9.34 | 25.91 |
| d2 | mask_mode=4 | edge | 76.36 | 1.59 | 10.37 | 5.82 | 20.20 | 7.37 | 22.30 |
| d2 | mask_mode=4 | interior | 84.46 | 5.66 | 14.24 | 5.31 | 20.90 | 9.45 | 26.07 |
| d3 | mask_mode=4 | all | 78.50 | 3.66 | 15.26 | 6.06 | 20.73 | 9.73 | 26.09 |
| d3 | mask_mode=4 | edge | 32.12 | 7.62 | 14.92 | 6.17 | 15.99 | 9.00 | 21.20 |
| d3 | mask_mode=4 | interior | 91.44 | 2.58 | 14.99 | 6.05 | 20.89 | 9.77 | 26.49 |
| d1 | patch_in_mask=True | all | 78.88 | 3.06 | 11.60 | 4.54 | 24.03 | 7.47 | 25.81 |
| d1 | patch_in_mask=True | edge | 76.07 | 2.53 | 10.13 | 5.51 | 30.16 | 7.06 | 31.88 |
| d1 | patch_in_mask=True | interior | 80.25 | 3.11 | 11.87 | 4.47 | 22.73 | 7.50 | 24.68 |
| d2 | patch_in_mask=True | all | 84.21 | 5.38 | 14.11 | 5.36 | 20.88 | 9.36 | 25.91 |
| d2 | patch_in_mask=True | edge | 81.04 | 1.59 | 10.37 | 6.17 | 20.23 | 7.73 | 22.32 |
| d2 | patch_in_mask=True | interior | 84.46 | 5.66 | 14.24 | 5.31 | 20.90 | 9.45 | 26.07 |
| d3 | patch_in_mask=True | all | 83.06 | 3.66 | 15.26 | 6.24 | 22.30 | 10.15 | 27.59 |
| d3 | patch_in_mask=True | edge | 61.83 | 7.62 | 14.92 | 7.44 | 27.92 | 13.02 | 31.36 |
| d3 | patch_in_mask=True | interior | 91.44 | 2.58 | 14.99 | 6.05 | 20.89 | 9.77 | 26.49 |
| d1 | edge_gate_px=3 | all | 77.84 | 3.06 | 11.60 | 4.49 | 23.41 | 7.39 | 25.39 |
| d1 | edge_gate_px=3 | edge | 67.65 | 2.53 | 10.13 | 4.75 | 29.49 | 6.14 | 31.32 |
| d1 | edge_gate_px=3 | interior | 80.25 | 3.11 | 11.87 | 4.47 | 22.73 | 7.50 | 24.68 |
| d2 | edge_gate_px=3 | all | 84.12 | 5.38 | 14.11 | 5.34 | 20.85 | 9.35 | 25.90 |
| d2 | edge_gate_px=3 | edge | 79.74 | 1.59 | 10.37 | 6.04 | 20.08 | 7.59 | 22.22 |
| d2 | edge_gate_px=3 | interior | 84.46 | 5.66 | 14.24 | 5.31 | 20.90 | 9.45 | 26.07 |
| d3 | edge_gate_px=3 | all | 79.37 | 3.66 | 15.26 | 6.04 | 20.61 | 9.79 | 26.03 |
| d3 | edge_gate_px=3 | edge | 37.79 | 7.62 | 14.92 | 5.83 | 16.31 | 10.32 | 21.53 |
| d3 | edge_gate_px=3 | interior | 91.44 | 2.58 | 14.99 | 6.05 | 20.89 | 9.77 | 26.49 |
| d1 | edge_gate_px=6 | all | 69.51 | 3.06 | 11.60 | 4.47 | 22.73 | 7.50 | 24.68 |
| d1 | edge_gate_px=6 | edge | 0.00 | 2.53 | 10.13 | — | — | — | — |
| d1 | edge_gate_px=6 | interior | 80.25 | 3.11 | 11.87 | 4.47 | 22.73 | 7.50 | 24.68 |
| d2 | edge_gate_px=6 | all | 78.43 | 5.38 | 14.11 | 5.31 | 20.89 | 9.46 | 26.07 |
| d2 | edge_gate_px=6 | edge | 0.00 | 1.59 | 10.37 | — | — | — | — |
| d2 | edge_gate_px=6 | interior | 84.50 | 5.66 | 14.24 | 5.31 | 20.89 | 9.46 | 26.07 |
| d3 | edge_gate_px=6 | all | 73.59 | 3.66 | 15.26 | 6.05 | 20.89 | 9.77 | 26.49 |
| d3 | edge_gate_px=6 | edge | 0.00 | 7.62 | 14.92 | — | — | — | — |
| d3 | edge_gate_px=6 | interior | 91.46 | 2.58 | 14.99 | 6.05 | 20.89 | 9.77 | 26.49 |
| d1 | edge_gate_px=9 | all | 51.98 | 3.06 | 11.60 | 4.42 | 22.84 | 7.48 | 24.77 |
| d1 | edge_gate_px=9 | edge | 0.00 | 2.53 | 10.13 | — | — | — | — |
| d1 | edge_gate_px=9 | interior | 60.02 | 3.11 | 11.87 | 4.42 | 22.84 | 7.48 | 24.77 |
| d2 | edge_gate_px=9 | all | 57.55 | 5.38 | 14.11 | 5.18 | 20.65 | 10.00 | 25.93 |
| d2 | edge_gate_px=9 | edge | 0.00 | 1.59 | 10.37 | — | — | — | — |
| d2 | edge_gate_px=9 | interior | 62.00 | 5.66 | 14.24 | 5.18 | 20.65 | 10.00 | 25.93 |
| d3 | edge_gate_px=9 | all | 44.84 | 3.66 | 15.26 | 6.54 | 22.92 | 11.00 | 30.29 |
| d3 | edge_gate_px=9 | edge | 0.00 | 7.62 | 14.92 | — | — | — | — |
| d3 | edge_gate_px=9 | interior | 55.72 | 2.58 | 14.99 | 6.54 | 22.92 | 11.00 | 30.29 |
| d1 | model_residual_gate=10 | all | 27.00 | 3.06 | 11.60 | 3.20 | 13.17 | 4.12 | 17.12 |
| d1 | model_residual_gate=10 | edge | 37.17 | 2.53 | 10.13 | 3.46 | 14.78 | 3.83 | 19.58 |
| d1 | model_residual_gate=10 | interior | 25.89 | 3.11 | 11.87 | 3.16 | 12.80 | 4.16 | 16.89 |
| d2 | model_residual_gate=10 | all | 52.53 | 5.38 | 14.11 | 4.20 | 14.68 | 7.37 | 20.70 |
| d2 | model_residual_gate=10 | edge | 56.10 | 1.59 | 10.37 | 3.97 | 11.76 | 5.26 | 17.08 |
| d2 | model_residual_gate=10 | interior | 52.25 | 5.66 | 14.24 | 4.23 | 14.87 | 7.63 | 21.23 |
| d3 | model_residual_gate=10 | all | 29.32 | 3.66 | 15.26 | 5.01 | 16.13 | 5.87 | 20.37 |
| d3 | model_residual_gate=10 | edge | 19.42 | 7.62 | 14.92 | 3.53 | 11.82 | 7.03 | 15.83 |
| d3 | model_residual_gate=10 | interior | 32.73 | 2.58 | 14.99 | 5.24 | 16.76 | 5.77 | 21.03 |
| d1 | model_residual_gate=15 | all | 39.19 | 3.06 | 11.60 | 3.83 | 16.37 | 5.52 | 18.50 |
| d1 | model_residual_gate=15 | edge | 48.80 | 2.53 | 10.13 | 3.50 | 16.85 | 4.31 | 20.35 |
| d1 | model_residual_gate=15 | interior | 38.31 | 3.11 | 11.87 | 3.89 | 16.15 | 5.82 | 18.09 |
| d2 | model_residual_gate=15 | all | 63.74 | 5.38 | 14.11 | 4.74 | 14.92 | 8.13 | 20.74 |
| d2 | model_residual_gate=15 | edge | 68.05 | 1.59 | 10.37 | 5.26 | 14.87 | 6.59 | 18.39 |
| d2 | model_residual_gate=15 | interior | 63.41 | 5.66 | 14.24 | 4.72 | 14.92 | 8.32 | 21.07 |
| d3 | model_residual_gate=15 | all | 32.83 | 3.66 | 15.26 | 5.72 | 18.31 | 6.52 | 20.80 |
| d3 | model_residual_gate=15 | edge | 22.40 | 7.62 | 14.92 | 4.35 | 14.12 | 7.62 | 15.90 |
| d3 | model_residual_gate=15 | interior | 36.52 | 2.58 | 14.99 | 5.83 | 18.74 | 6.35 | 21.94 |
| d1 | model_residual_gate=20 | all | 70.66 | 3.06 | 11.60 | 4.19 | 18.36 | 6.94 | 21.04 |
| d1 | model_residual_gate=20 | edge | 68.58 | 2.53 | 10.13 | 4.62 | 24.20 | 6.08 | 25.21 |
| d1 | model_residual_gate=20 | interior | 71.83 | 3.11 | 11.87 | 4.13 | 17.92 | 7.03 | 20.27 |
| d2 | model_residual_gate=20 | all | 71.77 | 5.38 | 14.11 | 4.70 | 15.36 | 8.65 | 21.43 |
| d2 | model_residual_gate=20 | edge | 74.29 | 1.59 | 10.37 | 5.68 | 17.67 | 7.20 | 20.55 |
| d2 | model_residual_gate=20 | interior | 71.57 | 5.66 | 14.24 | 4.64 | 15.18 | 8.78 | 21.47 |
| d3 | model_residual_gate=20 | all | 37.09 | 3.66 | 15.26 | 5.95 | 22.90 | 7.03 | 29.19 |
| d3 | model_residual_gate=20 | edge | 31.54 | 7.62 | 14.92 | 6.38 | 43.85 | 11.38 | 45.70 |
| d3 | model_residual_gate=20 | interior | 40.08 | 2.58 | 14.99 | 5.88 | 19.08 | 6.73 | 22.47 |
| d1 | combined | all | 69.88 | 3.06 | 11.60 | 4.13 | 18.03 | 6.89 | 20.67 |
| d1 | combined | edge | 62.03 | 2.53 | 10.13 | 4.26 | 20.46 | 5.58 | 22.92 |
| d1 | combined | interior | 71.87 | 3.11 | 11.87 | 4.12 | 17.92 | 7.03 | 20.27 |
| d2 | combined | all | 71.71 | 5.38 | 14.11 | 4.69 | 15.36 | 8.64 | 21.43 |
| d2 | combined | edge | 73.51 | 1.59 | 10.37 | 5.64 | 17.70 | 7.16 | 20.58 |
| d2 | combined | interior | 71.57 | 5.66 | 14.24 | 4.64 | 15.18 | 8.78 | 21.47 |
| d3 | combined | all | 34.46 | 3.66 | 15.26 | 5.85 | 18.85 | 6.53 | 22.07 |
| d3 | combined | edge | 20.10 | 7.62 | 14.92 | 5.46 | 14.39 | 6.83 | 16.41 |
| d3 | combined | interior | 39.00 | 2.58 | 14.99 | 5.89 | 19.26 | 6.48 | 22.35 |

| Episode | Configuration | Hz | Split | Centroid med mm | Centroid p95 mm | Fixed model med mm | Fixed model p95 mm | Rotation med ° | Rotation p95 ° | Held % | Compared % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | baseline_r2 | 10 | all | 5.43 | 11.08 | 7.44 | 12.42 | 8.88 | 17.09 | 0.00 | 97.00 |
| d1 | baseline_r2 | 10 | static | 3.46 | 10.24 | 4.07 | 11.57 | 5.51 | 15.99 | 0.00 | 96.88 |
| d1 | baseline_r2 | 10 | moving | 5.48 | 10.55 | 7.44 | 11.82 | 8.91 | 14.94 | 0.00 | 100.00 |
| d2 | baseline_r2 | 10 | all | 8.72 | 26.21 | 13.75 | 27.58 | 15.59 | 25.43 | 0.00 | 97.32 |
| d2 | baseline_r2 | 10 | static | 6.98 | 9.63 | 13.28 | 15.81 | 19.88 | 26.52 | 0.00 | 96.88 |
| d2 | baseline_r2 | 10 | moving | 14.63 | 27.44 | 18.35 | 28.94 | 16.68 | 25.50 | 0.00 | 100.00 |
| d3 | baseline_r2 | 10 | all | 7.62 | 24.45 | 9.63 | 29.37 | 14.25 | 33.11 | 0.00 | 97.27 |
| d3 | baseline_r2 | 10 | static | 8.36 | 27.47 | 10.14 | 32.75 | 17.99 | 44.96 | 0.00 | 100.00 |
| d3 | baseline_r2 | 10 | moving | 9.06 | 15.04 | 11.64 | 17.31 | 14.10 | 22.33 | 0.00 | 100.00 |
| d1 | patch_in_mask=True | 10 | all | 5.47 | 11.71 | 7.71 | 13.52 | 10.09 | 17.54 | 0.00 | 97.00 |
| d1 | patch_in_mask=True | 10 | static | 3.46 | 11.75 | 4.07 | 13.31 | 5.51 | 17.10 | 0.00 | 96.88 |
| d1 | patch_in_mask=True | 10 | moving | 6.20 | 10.55 | 7.71 | 11.82 | 9.18 | 15.63 | 0.00 | 100.00 |
| d2 | patch_in_mask=True | 10 | all | 8.72 | 26.21 | 13.75 | 27.58 | 15.59 | 25.43 | 0.00 | 97.32 |
| d2 | patch_in_mask=True | 10 | static | 6.98 | 9.63 | 13.28 | 15.81 | 19.88 | 26.52 | 0.00 | 96.88 |
| d2 | patch_in_mask=True | 10 | moving | 14.63 | 27.44 | 18.35 | 28.94 | 16.68 | 25.50 | 0.00 | 100.00 |
| d3 | patch_in_mask=True | 10 | all | 8.13 | 23.16 | 10.13 | 27.73 | 14.58 | 31.00 | 0.00 | 97.27 |
| d3 | patch_in_mask=True | 10 | static | 13.61 | 24.11 | 17.94 | 28.47 | 21.42 | 31.77 | 0.00 | 100.00 |
| d3 | patch_in_mask=True | 10 | moving | 9.06 | 15.04 | 11.64 | 17.31 | 14.10 | 22.33 | 0.00 | 100.00 |
| d1 | mask_mode=0 | 10 | all | 5.37 | 11.04 | 7.25 | 12.51 | 8.88 | 15.60 | 0.00 | 97.00 |
| d1 | mask_mode=0 | 10 | static | 3.46 | 11.36 | 4.07 | 14.63 | 5.51 | 19.48 | 0.00 | 96.88 |
| d1 | mask_mode=0 | 10 | moving | 5.48 | 10.55 | 7.44 | 11.82 | 8.91 | 14.94 | 0.00 | 100.00 |
| d2 | mask_mode=0 | 10 | all | 8.72 | 26.21 | 13.75 | 27.58 | 15.59 | 25.43 | 0.00 | 97.32 |
| d2 | mask_mode=0 | 10 | static | 6.98 | 9.63 | 13.28 | 15.81 | 19.88 | 26.52 | 0.00 | 96.88 |
| d2 | mask_mode=0 | 10 | moving | 14.63 | 27.44 | 18.35 | 28.94 | 16.68 | 25.50 | 0.00 | 100.00 |
| d3 | mask_mode=0 | 10 | all | 7.62 | 23.32 | 9.63 | 29.28 | 13.84 | 32.81 | 0.00 | 97.27 |
| d3 | mask_mode=0 | 10 | static | 7.57 | 26.65 | 10.14 | 34.54 | 17.86 | 56.49 | 0.00 | 100.00 |
| d3 | mask_mode=0 | 10 | moving | 9.06 | 15.04 | 11.64 | 17.31 | 14.10 | 22.33 | 0.00 | 100.00 |
| d1 | combined | 10 | all | 10.97 | 680.12 | 12.48 | 680.98 | 16.86 | 159.44 | 45.00 | 97.00 |
| d1 | combined | 10 | static | 3.51 | 8.35 | 4.23 | 10.74 | 5.79 | 16.11 | 0.00 | 96.88 |
| d1 | combined | 10 | moving | 346.86 | 626.62 | 352.24 | 628.22 | 112.94 | 170.97 | 100.00 | 100.00 |
| d2 | combined | 10 | all | 8.53 | 46.57 | 14.59 | 50.96 | 17.02 | 46.14 | 12.50 | 97.32 |
| d2 | combined | 10 | static | 6.98 | 9.63 | 13.28 | 15.86 | 20.40 | 27.18 | 0.00 | 96.88 |
| d2 | combined | 10 | moving | 20.03 | 119.56 | 22.68 | 122.84 | 18.99 | 63.98 | 28.89 | 100.00 |
| d3 | combined | 10 | all | 250.74 | 889.39 | 253.78 | 889.80 | 53.15 | 163.35 | 66.36 | 97.27 |
| d3 | combined | 10 | static | 802.10 | 938.83 | 802.32 | 939.36 | 37.72 | 96.46 | 53.85 | 100.00 |
| d3 | combined | 10 | moving | 312.73 | 586.95 | 315.24 | 587.62 | 113.45 | 171.80 | 100.00 | 100.00 |
