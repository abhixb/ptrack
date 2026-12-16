# Phase 6 · Expanded camera3 episodes

Partial real-camera3 replay. d1 3, d2 2, d3 3.

[Run configuration and machine-readable results](phase6_episodes.json)

[Full inventory](phase6_inventory.md) · [Sample list](phase6_sample_available.json) · [d2 review cues](phase6_d2_occlusion.json)

Confidence intervals resample whole episodes with replacement and compute the pooled frame p95 in each replicate. Additional episode splits follow reference centroid motion. The original three episode splits were reviewed from RGB.

| Episode | Configuration | Hz | Split | Centroid med mm | Centroid p95 mm | Fixed model med mm | Fixed model p95 mm | Rotation med ° | Rotation p95 ° | Held % | Compared % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1/episode12 | baseline_r2 | 10 | all | 4.48 | 10.87 | 9.45 | 16.59 | 13.59 | 24.97 | 0.00 | 97.17 |
| d1/episode12 | baseline_r2 | 10 | static | 4.08 | 9.89 | 8.53 | 14.81 | 12.98 | 25.25 | 0.00 | 96.43 |
| d1/episode12 | baseline_r2 | 10 | moving | 9.27 | 14.61 | 11.27 | 18.40 | 14.70 | 23.59 | 0.00 | 100.00 |
| d1/episode12 | in-mask median | 10 | all | 4.51 | 12.76 | 9.34 | 17.12 | 13.87 | 25.24 | 0.00 | 97.17 |
| d1/episode12 | in-mask median | 10 | static | 3.93 | 11.63 | 8.63 | 15.99 | 12.54 | 26.14 | 0.00 | 96.43 |
| d1/episode12 | in-mask median | 10 | moving | 8.93 | 14.61 | 11.27 | 18.40 | 14.70 | 23.59 | 0.00 | 100.00 |
| d1/episode22 | baseline_r2 | 10 | all | 4.64 | 13.46 | 7.67 | 15.28 | 8.17 | 16.37 | 0.00 | 97.22 |
| d1/episode22 | baseline_r2 | 10 | static | 4.13 | 11.96 | 7.03 | 14.35 | 9.98 | 16.94 | 0.00 | 96.51 |
| d1/episode22 | baseline_r2 | 10 | moving | 10.10 | 16.09 | 10.89 | 16.26 | 6.01 | 11.43 | 0.00 | 100.00 |
| d1/episode22 | in-mask median | 10 | all | 5.03 | 13.46 | 7.94 | 15.44 | 8.46 | 16.68 | 0.00 | 97.22 |
| d1/episode22 | in-mask median | 10 | static | 4.19 | 9.99 | 7.13 | 14.36 | 9.95 | 16.89 | 0.00 | 96.51 |
| d1/episode22 | in-mask median | 10 | moving | 10.10 | 16.09 | 10.89 | 16.26 | 6.01 | 11.43 | 0.00 | 100.00 |
| d1/episode5 | baseline_r2 | 10 | all | 5.43 | 11.08 | 7.44 | 12.42 | 8.88 | 17.09 | 0.00 | 97.00 |
| d1/episode5 | baseline_r2 | 10 | static | 3.46 | 10.24 | 4.07 | 11.57 | 5.51 | 15.99 | 0.00 | 96.88 |
| d1/episode5 | baseline_r2 | 10 | moving | 5.48 | 10.55 | 7.44 | 11.82 | 8.91 | 14.94 | 0.00 | 100.00 |
| d1/episode5 | in-mask median | 10 | all | 5.47 | 11.71 | 7.71 | 13.52 | 10.09 | 17.54 | 0.00 | 97.00 |
| d1/episode5 | in-mask median | 10 | static | 3.46 | 11.75 | 4.07 | 13.31 | 5.51 | 17.10 | 0.00 | 96.88 |
| d1/episode5 | in-mask median | 10 | moving | 6.20 | 10.55 | 7.71 | 11.82 | 9.18 | 15.63 | 0.00 | 100.00 |
| d2/episode12 | baseline_r2 | 10 | all | 8.16 | 15.12 | 13.47 | 25.61 | 16.30 | 49.34 | 5.93 | 94.07 |
| d2/episode12 | baseline_r2 | 10 | static | 6.05 | 12.93 | 8.40 | 25.79 | 13.28 | 50.25 | 9.72 | 90.28 |
| d2/episode12 | baseline_r2 | 10 | moving | 9.79 | 18.67 | 14.23 | 22.94 | 17.97 | 43.55 | 0.00 | 100.00 |
| d2/episode12 | in-mask median | 10 | all | 7.89 | 16.54 | 13.47 | 25.29 | 17.85 | 45.90 | 5.93 | 94.07 |
| d2/episode12 | in-mask median | 10 | static | 5.19 | 11.86 | 11.83 | 25.10 | 13.28 | 49.60 | 9.72 | 90.28 |
| d2/episode12 | in-mask median | 10 | moving | 9.99 | 19.06 | 14.53 | 26.13 | 17.97 | 42.26 | 0.00 | 100.00 |
| d2/episode5 | baseline_r2 | 10 | all | 8.72 | 26.21 | 13.75 | 27.58 | 15.59 | 25.43 | 0.00 | 97.32 |
| d2/episode5 | baseline_r2 | 10 | static | 6.98 | 9.63 | 13.28 | 15.81 | 19.88 | 26.52 | 0.00 | 96.88 |
| d2/episode5 | baseline_r2 | 10 | moving | 14.63 | 27.44 | 18.35 | 28.94 | 16.68 | 25.50 | 0.00 | 100.00 |
| d2/episode5 | in-mask median | 10 | all | 8.72 | 26.21 | 13.75 | 27.58 | 15.59 | 25.43 | 0.00 | 97.32 |
| d2/episode5 | in-mask median | 10 | static | 6.98 | 9.63 | 13.28 | 15.81 | 19.88 | 26.52 | 0.00 | 96.88 |
| d2/episode5 | in-mask median | 10 | moving | 14.63 | 27.44 | 18.35 | 28.94 | 16.68 | 25.50 | 0.00 | 100.00 |
| d3/episode12 | baseline_r2 | 10 | all | 5.80 | 14.17 | 9.78 | 17.16 | 12.26 | 25.67 | 13.91 | 85.22 |
| d3/episode12 | baseline_r2 | 10 | static | 5.17 | 11.63 | 9.60 | 15.99 | 14.15 | 26.84 | 17.39 | 81.52 |
| d3/episode12 | baseline_r2 | 10 | moving | 9.87 | 18.37 | 12.19 | 19.48 | 11.16 | 16.40 | 0.00 | 100.00 |
| d3/episode12 | in-mask median | 10 | all | 5.47 | 14.86 | 9.74 | 16.51 | 12.06 | 24.56 | 13.91 | 85.22 |
| d3/episode12 | in-mask median | 10 | static | 5.07 | 11.90 | 9.60 | 15.18 | 13.95 | 25.36 | 17.39 | 81.52 |
| d3/episode12 | in-mask median | 10 | moving | 9.87 | 18.37 | 12.19 | 19.48 | 11.16 | 16.40 | 0.00 | 100.00 |
| d3/episode22 | baseline_r2 | 10 | all | 8.98 | 24.87 | 11.21 | 27.83 | 12.28 | 37.75 | 0.00 | 97.54 |
| d3/episode22 | baseline_r2 | 10 | static | 11.37 | 24.91 | 16.57 | 27.91 | 16.18 | 41.48 | 0.00 | 96.91 |
| d3/episode22 | baseline_r2 | 10 | moving | 6.63 | 18.79 | 9.06 | 20.00 | 7.48 | 20.70 | 0.00 | 100.00 |
| d3/episode22 | in-mask median | 10 | all | 8.98 | 24.05 | 11.81 | 29.74 | 12.33 | 36.31 | 0.00 | 97.54 |
| d3/episode22 | in-mask median | 10 | static | 12.04 | 24.77 | 16.90 | 30.53 | 14.53 | 36.65 | 0.00 | 96.91 |
| d3/episode22 | in-mask median | 10 | moving | 6.37 | 14.99 | 8.96 | 16.67 | 8.03 | 20.51 | 0.00 | 100.00 |
| d3/episode5 | baseline_r2 | 10 | all | 7.62 | 24.45 | 9.63 | 29.37 | 14.25 | 33.11 | 0.00 | 97.27 |
| d3/episode5 | baseline_r2 | 10 | static | 8.36 | 27.47 | 10.14 | 32.75 | 17.99 | 44.96 | 0.00 | 100.00 |
| d3/episode5 | baseline_r2 | 10 | moving | 9.06 | 15.04 | 11.64 | 17.31 | 14.10 | 22.33 | 0.00 | 100.00 |
| d3/episode5 | in-mask median | 10 | all | 8.13 | 23.16 | 10.13 | 27.73 | 14.58 | 31.00 | 0.00 | 97.27 |
| d3/episode5 | in-mask median | 10 | static | 13.61 | 24.11 | 17.94 | 28.47 | 21.42 | 31.77 | 0.00 | 100.00 |
| d3/episode5 | in-mask median | 10 | moving | 9.06 | 15.04 | 11.64 | 17.31 | 14.10 | 22.33 | 0.00 | 100.00 |

| Configuration | Split | Metric | Episodes | Pooled p95 | 95% CI low | 95% CI high |
|---|---|---|---|---|---|---|
| baseline_r2 | all | centroid | 8 | 19.34 | 13.59 | 24.73 |
| baseline_r2 | all | model | 8 | 25.79 | 18.82 | 27.63 |
| baseline_r2 | all | rotation | 8 | 33.75 | 24.43 | 42.85 |
| baseline_r2 | moving | centroid | 8 | 20.03 | 15.14 | 26.59 |
| baseline_r2 | moving | model | 8 | 23.48 | 17.62 | 27.66 |
| baseline_r2 | moving | rotation | 8 | 31.52 | 19.65 | 38.49 |
| baseline_r2 | static | centroid | 8 | 19.35 | 11.41 | 24.99 |
| baseline_r2 | static | model | 8 | 26.51 | 16.14 | 29.98 |
| baseline_r2 | static | rotation | 8 | 37.13 | 26.00 | 47.16 |
| baseline_r2 | unknown | centroid | 3 | 18.66 | 11.78 | 25.62 |
| baseline_r2 | unknown | model | 3 | 20.42 | 13.65 | 26.21 |
| baseline_r2 | unknown | rotation | 3 | 22.49 | 21.74 | 26.63 |
| in-mask median | all | centroid | 8 | 21.18 | 14.70 | 23.92 |
| in-mask median | all | model | 8 | 25.71 | 18.47 | 27.85 |
| in-mask median | all | rotation | 8 | 32.96 | 23.82 | 41.49 |
| in-mask median | moving | centroid | 8 | 20.03 | 15.16 | 26.59 |
| in-mask median | moving | model | 8 | 24.47 | 17.18 | 27.66 |
| in-mask median | moving | rotation | 8 | 31.04 | 19.73 | 41.31 |
| in-mask median | static | centroid | 8 | 21.54 | 11.59 | 23.74 |
| in-mask median | static | model | 8 | 26.64 | 16.16 | 28.40 |
| in-mask median | static | rotation | 8 | 34.52 | 25.30 | 43.10 |
| in-mask median | unknown | centroid | 3 | 18.66 | 11.78 | 25.62 |
| in-mask median | unknown | model | 3 | 20.42 | 15.25 | 26.21 |
| in-mask median | unknown | rotation | 3 | 23.44 | 19.30 | 30.76 |
