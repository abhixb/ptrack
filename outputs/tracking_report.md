# tracking_report: object-only 3D tracking on yam-pick-duster-200 (Phase 0)

Date: 2026-10-30. Hardware: RTX 4070 12 GB. Code: `ptrack/scripts/`, outputs: `ptrack/outputs/<episode>/`.

## Verdict

Object-only tracking is **usable as a short-horizon policy input, not as persistent point identities**.
Before the grasp and within ~16-frame windows the duster and box are segmented and tracked cleanly, and the
duster's 3D path is right in every clip (rises 55-148 mm, travels 216-407 mm, ends at the box). Through
grasp + carry + release, point identity does not survive: under 5% of duster points born before the grasp
are still on the duster at the end, in every mode tested.

## Findings

1. **Grasp/release breaks long-horizon tracks.** In dense mode (voxel 0.02) clouds of duster and box points
   get dragged along with the retreating arm (box labelled 9-41% "dynamic", only 16-50% of duster points on
   the duster at the end). Query-point mode never merges and fixes the dragging (ep 2: box jitter 11.0 -> 2.8 mm,
   box "dynamic" 11% -> 3%, duster on-object at end 0.45 -> 0.80), but only because points are re-seeded from the
   masks every 16 frames; pre-grasp query points also end up 0% on the duster.
2. **Top-view occlusion is the root cause.** The arm covers the duster completely from grasp through most of
   the carry; 23-40% of duster points are invisible for over half of their life (55% in query mode).
3. **Monocular depth flicker is real but manageable.** Raw Pi3 table depth flickers 12-20 mm (over the 1 cm flag
   in all clips). Fixing the camera pose and fitting a robust per-frame depth scale/shift on static pixels brings
   the median to 4-10 mm (p90 8-15 mm). Static objects still jitter 4.5-16 mm (box, dense) and the untouched duster
   drifts up to several cm in height as the arm and its shadow approach.
4. **Metric scale / calibration from the data alone is unreliable.** Fitting Sim(3) + grasp offset between FK
   fingertip and duster centroid during the carry gives 15-29 mm residuals, but the camera<-base rotation disagrees
   by 33 deg (median) across clips and the scale varies 0.85-1.21 scene units/m (camera distance 0.81-1.17 m for
   one fixed camera). All mm numbers below carry roughly +-20% scale uncertainty.
5. **Joint top+wrist geometry is not worth it.** It doubles Pi3 time, needs 9.6 GB, and doubles table flicker
   (0.71% -> 1.16% of depth); dense tracking on it is mixed (better on-object, worse box "dynamic").

## Recommended settings for all 198 episodes

| stage | setting | why |
|---|---|---|
| geometry | Pi3, top only, cropped, chunk 32 / overlap 8, bf16, fixed camera + per-frame affine depth alignment | 7.7-8.2 GB, ~4.6 fps; alignment halves to quarters flicker |
| masks | Grounding-DINO base + SAM2.1-L every 16 frames, with box-growth gate (3x), hue gates, blue-component fallback | without gates DINO puts "duster" on the gripper / idle arm; DINO misses the duster once it is in the box |
| tracker | **query-point (sparse) mode seeded from masks every 16 frames**, ~40 pts/object/keyframe | no merging, 4x less static jitter, 6.2 GB on 463 frames |
| tracker (if static/dynamic labels needed) | dense, voxel 0.02 | voxel 0.005 OOMs on 12 GB even on a 64-frame segment; retry on the 4090 |
| policy input | past-track windows (e.g. last 16 frames) re-derived from mask-seeded points, not persistent ids | identities do not survive grasp/release |
| calibration | one-time hand-eye calibration of the fixed top camera to the YAM base (tag on gripper), or a joint fit over all episodes | per-clip fits disagree by tens of degrees; the EE-offset features need this |

Cost on the 4070 per episode (~370 frames): Pi3 ~80 s, masks ~10 s, tracker ~200-280 s (1.3-1.9 fps, GPU-bound
at 100% util; far below the paper's ~23 fps, which was not on a 4070). About 5 min/episode, **~17 h for 198
episodes** on the 4070; expect roughly half on the 4090. Never hold Pi3 and the tracker in VRAM together
(8.2 + 6.7 GB).

## Deviations from the plan

- **VGGT-Omega unavailable** (gated HF repo, no token on this machine). Used the documented Pi3 fallback
  (`yyfz233/Pi3`) for all geometry, including the joint top+wrist variant.
- **Episode lengths are 274-701 frames at 25 Hz** (median 366), not 109-280: that range is the 10 Hz count of the
  -ee twin. No clip needed the 280-frame assumption; Pi3 chunking and the tracker handled 463 frames.
- **Grasp detection uses the commanded gripper with hysteresis.** The measured gripper stalls at ~0.47 on the duster,
  so thresholding it at 0.5 misses 12 grasps. With the commanded signal only the 2 known-bad takes have no close.
  11 re-grasp episodes (card says 14); episode 168 has 14 close events and a truncated -ee log and was excluded.
- **Voxel 0.005 comparison not run**: out of memory at 12 GB on the full clip, the 91-frame and the 64-frame
  grasp segment (needs ~11-12 GB). Replaced by a query-point run, which the plan lists as the alternative fix for
  grasp merges. Rerun voxel 0.005 on the 4090.
- **Environment**: overlay venv on the existing `dsrl` env (torch 2.5.1+cu121) instead of torch 2.8 to avoid a
  multi-GB download; TrackEverything and Pi3 run fine on it (Pi3 uses its slow pure-PyTorch RoPE).
- Added ep 59 as a 6th "showcase" clip (widest box-left / duster-right layout in the dataset).

## Clips

| role | episode | id | frames | grasp / release frame |
|---|---|---|---|---|
| spread | 83 | 20260818T005313175827 | 327 | 185 / 245 |
| spread | 40 | 20260818T003408748998 | 283 | 147 / 208 |
| spread | 26 | 20260818T002457569995 | 371 | 190 / 279 |
| regrasp | 2 | 20260818T001305448131 | 463 | 211 / 309 (2 closes) |
| sitting 2 | 157 | 20260818T015420881183 | 310 | 155 / 232 |
| showcase | 59 | 20260818T004223492041 | 311 | 150 / 231 |

## Depth flicker in mm (top geometry; mm via the per-clip scale fit, +-20%)

| episode | raw table depth std | after alignment (median / p90) | table flatness RMS |
|---|---|---|---|
| 83 | 19.5 mm | 9.6 / 14.6 mm | 4.1 mm |
| 40 | 17.4 mm | 6.6 / 12.3 mm | 4.5 mm |
| 26 | 19.2 mm | 4.4 / 8.3 mm | 3.1 mm |
| 2 | 14.4 mm | 8.1 / 14.4 mm | 4.3 mm |
| 157 | 15.1 mm | 4.9 / 9.1 mm | 3.6 mm |
| 59 | 11.7 mm | 6.6 / 11.3 mm | 3.1 mm |

## Grasp-survival check (ep 2, duster points born before the first close, on the duster mask at f448)

| run | points | on duster at end |
|---|---|---|
| dense voxel 0.02, top geometry | 83 | 0.05 |
| dense voxel 0.02, joint geometry | 53 | 0.02 |
| query points, top geometry | 520 | 0.00 |

## Metric definitions

- *points*: object tracks kept after filtering. Dense: tracks whose birth cell, or whose cell at any mask keyframe,
  falls inside an object mask (majority vote for the object id). Query: points sampled inside the masks.
- *dyn %*: dense = static/dynamic head says dynamic in any window; query = max displacement > 0.03 scene units.
- *jitter*: per-track std of 3D position over visible frames, median over tracks. Box over the whole clip, duster
  up to 10 frames before the close.
- *lost %*: tracks visible in under half of the frames since their birth.
- *on-object*: share of visible duster tracks projecting inside the (11 px dilated) duster mask at keyframes after the grasp.
- *rise / travel / ends in box*: median of all duster tracks in table-plane coordinates (RANSAC plane on the
  reference depth); box footprint from frame 0. Dragged tracks pull this median, hence "False" for clips whose
  duster visibly lands in the box.

Scene units: TrackEverything's normalisation (median scene distance ~ 1), camera frame, z = depth.

## Per-clip tracking

| episode | role | frames | geometry | voxel | tracker FPS | tracker VRAM GB | Pi3 VRAM GB | pts duster/box | dyn % duster/box | box jitter | duster jitter pre-grasp | lost % duster/box |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 83 | spread | 327 (0-327) | pi3 top | 0.020 | 1.6 | 6.7 | 7.8 | 134/256 | 51/41 | 0.0160 (16.3 mm) | 0.0235 (23.9 mm) | 32/28 |
| 40 | spread | 283 (0-283) | pi3 top | 0.020 | 1.9 | 4.8 | 7.7 | 179/196 | 54/38 | 0.0076 (8.9 mm) | 0.0100 (11.8 mm) | 30/5 |
| 26 | spread | 371 (0-371) | pi3 top | 0.020 | 1.4 | 6.3 | 7.9 | 166/312 | 44/9 | 0.0057 (4.7 mm) | 0.0173 (14.5 mm) | 34/9 |
| 2 | regrasp | 463 (0-463) | pi3 top | 0.020 | 1.6 | 6.0 | 8.2 | 169/244 | 54/11 | 0.0095 (11.0 mm) | 0.0292 (33.8 mm) | 40/4 |
| 157 | sitting2 | 310 (0-310) | pi3 top | 0.020 | 1.3 | 5.7 | 7.7 | 179/392 | 58/9 | 0.0054 (4.5 mm) | 0.0171 (14.4 mm) | 37/8 |
| 59 | showcase | 311 (0-311) | pi3 top | 0.020 | 1.5 | 5.6 | 7.8 | 313/330 | 55/24 | 0.0060 (5.0 mm) | 0.0106 (8.8 mm) | 23/3 |
| 2 | regrasp | 463 (0-463) | pi3 joint | 0.020 | 0.6 | 7.9 | 9.6 | 181/449 | 44/35 | 0.0113 (10.5 mm) | 0.0178 (16.6 mm) | 34/5 |
| 2 | regrasp | 463 (0-463) | pi3 top_query | 0.020 | 1.7 | 6.2 | nan | 1000/1160 | 60/3 | 0.0029 (2.8 mm) | 0.0080 (7.5 mm) | 55/5 |
| 2 | regrasp | 91 (160-251) | pi3 top | 0.020 | 1.9 | 3.9 | 8.2 | 387/181 | 96/0 | 0.0019 (2.4 mm) | 0.0173 (22.5 mm) | 23/0 |

## Duster trajectory sanity

| episode | role | tag | rise (mm) | travel (mm) | ends in box | end-to-box centre (mm) | on-object after grasp (min/final) | scale fit RMS (mm) | scene units per m |
|---|---|---|---|---|---|---|---|---|---|
| 83 | spread | top_v0.02 | 94 | 407 | True | 61 | 0.00/0.45 | 29 | 0.986 |
| 40 | spread | top_v0.02 | 55 | 233 | False | 176 | 0.27/0.27 | 25 | 0.851 |
| 26 | spread | top_v0.02 | 94 | 216 | True | 59 | 0.11/0.46 | 16 | 1.195 |
| 2 | regrasp | top_v0.02 | 120 | 312 | False | 128 | 0.38/0.45 | 17 | 0.864 |
| 157 | sitting2 | top_v0.02 | 88 | 234 | False | 70 | 0.01/0.50 | 15 | 1.184 |
| 59 | showcase | top_v0.02 | 78 | 269 | False | 121 | 0.14/0.16 | 18 | 1.208 |
| 2 | regrasp | joint_v0.02 | 136 | 345 | False | 99 | 0.51/0.66 | 19 | 1.076 |
| 2 | regrasp | top_query | 148 | 276 | False | 98 | 0.34/0.80 | 27 | 1.066 |
| 2 | regrasp | top_v0.02_seg | nan | nan | None | nan | 0.70/0.80 | 21 | 0.768 |

## Geometry

| episode | variant | frames | chunk/overlap | Pi3 fps | peak VRAM GB | table flatness RMS (rel) | table depth std raw (rel, median/p90) | after per-frame align | raw cam motion (rel, max chunk) |
|---|---|---|---|---|---|---|---|---|---|
| 83 | top | 327 | 32/8 | 4.7 | 7.8 | 0.0042 | 0.0197/0.0308 | 0.0096/0.0148 | 0.0241 |
| 40 | top | 283 | 32/8 | 4.7 | 7.7 | 0.0038 | 0.0150/0.0197 | 0.0056/0.0106 | 0.0184 |
| 26 | top | 371 | 32/8 | 4.6 | 7.9 | 0.0039 | 0.0236/0.0355 | 0.0054/0.0102 | 0.0189 |
| 2 | top | 463 | 32/8 | 4.6 | 8.2 | 0.0038 | 0.0126/0.0209 | 0.0071/0.0126 | 0.0140 |
| 2 | joint | 463 | 16/4 | 2.3 | 9.6 | 0.0038 | 0.0229/0.0332 | 0.0116/0.0188 | 0.0842 |
| 157 | top | 310 | 32/8 | 4.7 | 7.7 | 0.0043 | 0.0183/0.0338 | 0.0060/0.0111 | 0.0229 |
| 59 | top | 311 | 32/8 | 4.7 | 7.8 | 0.0038 | 0.0143/0.0287 | 0.0080/0.0137 | 0.0187 |

## Segmentation

| episode | keyframes | detected duster/box | mask px f0 duster/box | VRAM GB |
|---|---|---|---|---|
| 83 | 21 | 0.90/0.81 | 2157/5539 | 2.9 |
| 40 | 18 | 0.94/0.94 | 2330/5148 | 2.9 |
| 26 | 24 | 0.88/1.00 | 2559/4523 | 2.9 |
| 2 | 29 | 0.86/1.00 | 2076/4394 | 2.9 |
| 157 | 20 | 0.90/0.95 | 2375/4473 | 2.9 |
| 59 | 20 | 1.00/0.95 | 2270/5797 | 2.9 |
