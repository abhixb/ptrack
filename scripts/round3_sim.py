"""Bounded RoboTrack-15M experiment using true 3D body trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np
import requests
from scipy.ndimage import distance_transform_edt

from bench_round3 import (Clip, ROOT, lift, load_clip, load_config, metric, save_md, splits,
                          table, write_results)
from cup_metrics import Poses, RigidFit, fit_sequence, kabsch, pose_errors
from cup_tracking import Episode, OnlineTracker, track_episode
from round3_measurement import comparison
from round3_robotracker import selected_settings

REPOSITORY = "https://huggingface.co/datasets/allenai/RoboTrack-15M/resolve"


def fetch(url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with requests.get(url, timeout=(20, 100), stream=True) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(1 << 20):
                handle.write(chunk)
    temporary.replace(path)
    return path


def candidates(config, seed):
    opts = config["simulation"]
    root = ROOT / "data/round3_15m"
    base_url = f"{REPOSITORY}/{opts['revision']}"
    manifest = fetch(f"{base_url}/manifests/metadata_short.jsonl", root / "metadata_short.jsonl")
    houses = {}
    for line in manifest.read_text().splitlines():
        row = json.loads(line)
        if row["camera"] == "exo_camera_1":
            houses.setdefault(row["house_id"], row)
    rng = np.random.default_rng(seed)
    ids = rng.choice(sorted(houses), size=min(len(houses), opts["candidate_count"]), replace=False)
    remainder = sorted(set(houses).difference(ids))
    extras = rng.choice(remainder, size=min(len(remainder), opts["extra_candidate_count"]), replace=False)
    return root, base_url, [houses[int(house)] for house in np.r_[ids, extras]]


def identify_body(world, visible, ids):
    """Find a compact body that starts stationary and moves predominantly up."""
    choices = []
    total = len(world)
    for label in np.unique(ids):
        ids_on_body = np.flatnonzero(ids == label)
        present = np.max(visible[:max(1, total // 4), ids_on_body].sum(axis=1))
        if present < 12:
            continue
        centers = np.median(world[:, ids_on_body], axis=1)
        motion = centers - centers[0]
        start = np.linalg.norm(motion[:max(2, total // 6)], axis=1).max()
        height = float(np.median(motion[-max(3, total // 8):, 2]))
        lateral = float(np.median(np.linalg.norm(motion[-max(3, total // 8):, :2], axis=1)))
        extent = np.linalg.norm(np.ptp(world[0, ids_on_body], axis=0))
        if start < .025 and .035 <= height <= .22 and extent <= .35:
            cost = start * 2 + lateral + abs(height - .08) * .25
            choices.append((cost, -int(present), int(label), ids_on_body))
    return min(choices, key=lambda item: item[:3]) if choices else None


def calibrate(world, xy, visible, K):
    usable = visible[0] & np.isfinite(xy[0]).all(axis=1)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        np.ascontiguousarray(world[0, usable]), np.ascontiguousarray(xy[0, usable]),
        K, None, reprojectionError=1.0, iterationsCount=150,
    )
    if not ok or inliers is None or len(inliers) < 30:
        raise ValueError("World-to-camera solve failed")
    rotation = cv2.Rodrigues(rvec)[0]
    camera = world @ rotation.T + tvec.ravel()
    selected = visible & (camera[..., 2] > 0)
    estimates = camera[selected, :2] / camera[selected, 2:3] * np.diag(K)[:2] + K[:2, 2]
    error = np.linalg.norm(estimates - xy[selected], axis=1)
    p95 = float(np.quantile(error, .95))
    if p95 > 2:
        raise ValueError(f"Fixed exo projection p95 {p95:.2f} px")
    return camera, p95


def mask_and_depth(xy, z, visible, body, size, radius):
    h, w = size
    mask = np.zeros(size, np.uint8)
    pixels = np.rint(xy).astype(int)
    x, y = pixels.T
    good = visible & (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hull = pixels[good & body]
    if len(hull) >= 3:
        cv2.fillConvexPoly(mask, cv2.convexHull(hull.astype(np.int32)), 1)
    sparse = np.full(size, np.inf, dtype=np.float32)
    np.minimum.at(sparse, (y[good], x[good]), z[good])
    observed = np.isfinite(sparse)
    distance, nearest = distance_transform_edt(~observed, return_indices=True)
    depth = np.where(distance <= radius, sparse[tuple(nearest)], 0).astype(np.float32)
    return mask.astype(bool), depth


def select_points(pixels, candidates, count):
    pool = pixels[candidates]
    current = int(np.argmin(np.linalg.norm(pool - pool.mean(axis=0), axis=1)))
    distances = np.full(len(pool), np.inf)
    chosen = []
    for _ in range(min(count, len(pool))):
        chosen.append(candidates[current])
        distances = np.minimum(distances, np.sum((pool - pool[current]) ** 2, axis=1))
        distances[current] = -1
        current = int(np.argmax(distances))
    return np.asarray(chosen)


def estimate_noise(config, base, source):
    stable_errors, edge_errors = [], []
    for name in source["episodes"]:
        clip = load_clip(config, base, source, name, 20)
        measured = lift(clip, base, {})
        first_start, first_end = config["intervals"][name]["static"][0]
        z = measured.depth_m[first_start:first_end]
        for samples in z.T:
            values = samples[np.isfinite(samples)]
            if len(values) >= 8:
                stable_errors.extend((values - np.median(values)).tolist())
        err = (measured.depth_m - clip.ref_xyz[..., 2]) * 1000
        edge = (measured.boundary_px >= 0) & (measured.boundary_px < 6) & clip.ref_visible & np.isfinite(err)
        edge_errors.extend(err[edge].tolist())
    gaussian_mm = float(1.4826 * np.median(np.abs(stable_errors)) * 1000)
    wrong = np.asarray(edge_errors)
    mixed = wrong[np.abs(wrong) > 30]
    return dict(sigma_mm=gaussian_mm, mixture_probability=float(len(mixed) / len(wrong)),
                mixed_residuals_mm=mixed.tolist())


def simulate_one(record, root, base_url, config, base, noise, tracker, flags, threshold):
    from robotrack.bench import read_frames

    tracks_path = root / record["point_tracks_file"]
    with np.load(tracks_path) as data:
        xy, world = data["trajs_2d"], data["points_3d"]
        visible, ids, K = data["visibility"] > .5, data["body_ids"], data["intrinsics"].astype(np.float64)
    selection = identify_body(world, visible, ids)
    if selection is None:
        raise ValueError("No compact stationary-then-lifted body with enough visible tracks")
    _, _, body_id, object_indices = selection
    camera, projection_p95 = calibrate(world, xy, visible, K)
    raster_size = (int(round(K[1, 2] * 2)), int(round(K[0, 2] * 2)))
    body = ids == body_id
    masks, z = zip(*(mask_and_depth(p, c[:, 2], v, body, raster_size, config["simulation"]["sparse_fill_px"])
                     for p, c, v in zip(xy, camera, visible, strict=True)))
    masks, z = np.stack(masks), np.stack(z)
    options = config["simulation"]
    seed_candidates = []
    for t in range(len(xy) // 4):
        clearance = cv2.distanceTransform(masks[t].astype(np.uint8), cv2.DIST_L2, 5)
        u, v = np.rint(xy[t, object_indices]).astype(int).T
        u = np.clip(u, 0, raster_size[1] - 1)
        v = np.clip(v, 0, raster_size[0] - 1)
        valid = (clearance[v, u] >= options["seed_erosion_px"]) & visible[t, object_indices]
        count = min(int(valid.sum()), base["queries"])
        if count >= options["min_seed_queries"]:
            seed_candidates.append((count, t, object_indices[valid]))
        if count == base["queries"]:
            break
    if not seed_candidates:
        raise ValueError(f"Fewer than {options['min_seed_queries']} interior seeds in the first quarter")
    _, start, candidates = max(seed_candidates, key=lambda entry: (entry[0], -entry[1]))
    selected = select_points(xy[start], candidates, base["queries"])
    video_path = fetch(f"{base_url}/{record['file_name']}", root / record["file_name"])
    rgb = np.stack(read_frames(video_path))
    if len(rgb) != len(xy) or tuple(rgb.shape[1:3]) != raster_size:
        raise ValueError("RGB and point-track arrays have different shapes")
    times = np.arange(len(rgb) - start) / config["simulation"]["rate_hz"]
    rgb, masks, z = rgb[start:], masks[start:], z[start:]
    true_xy, xyz, known_visibility = xy[start:, selected], camera[start:, selected], visible[start:, selected]
    shape = camera[start, object_indices]
    centered = shape - shape.mean(axis=0)
    oracle_r, oracle_t, ok = kabsch(np.broadcast_to(centered, camera[start:, object_indices].shape),
                                    camera[start:, object_indices])
    if not np.all(ok):
        raise ValueError("True object shape is degenerate")
    oracle = Poses(oracle_r, oracle_t, np.zeros(len(rgb), bool), np.ones(len(rgb)), xyz)
    estimate_uv, estimate_vis = track_episode(tracker, rgb, true_xy[0].copy())
    phase = np.where(np.linalg.norm(np.diff(oracle_t, axis=0, prepend=oracle_t[:1]), axis=1) * 1000 >=
                     config["simulation"]["moving_mm_per_frame"], "moving", "static")
    rng = np.random.default_rng(np.random.SeedSequence([base["seed"], record["house_id"]]))
    noisy = np.where(z > 0, z + rng.normal(0, noise["sigma_mm"] / 1000, z.shape), 0).astype(np.float32)
    for t, mask in enumerate(masks):
        radius = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        mix = (radius > 0) & (radius <= 6) & (z[t] > 0) & (
            rng.random(mask.shape) < noise["mixture_probability"])
        noisy[t, mix] += rng.choice(noise["mixed_residuals_mm"], size=mix.sum()) / 1000
    summary = []
    for stage, track, vis, depth in (
        ("true_3d", true_xy, known_visibility, z),
        ("true_2d_clean_depth", true_xy, known_visibility, z),
        ("true_2d_noisy_depth", true_xy, known_visibility, noisy),
        ("tracker_2d_clean_depth", estimate_uv, estimate_vis, z),
        ("tracker_2d_noisy_depth", estimate_uv, estimate_vis, noisy),
    ):
        ep = Episode(rgb, depth, times, K, "pinhole", np.zeros(5))
        clip = Clip(record["file_name"], record["point_tracks_file"], ep, masks, true_xy[0],
                    track, vis, xyz, np.ones_like(vis), phase, np.arange(start, start + len(rgb)), oracle, shape)
        raw = np.where(vis[..., None], xyz, np.nan) if stage == "true_3d" else lift(clip, base, flags).xyz
        rigid = {**base["rigid"], "inlier_mm": threshold}
        regular = fit_sequence(raw, rigid, times, filtered=True, seed=base["seed"])
        fit_modes = {"pipeline": regular}
        if options.get("oracle_initialized_diagnostic"):
            fitter = RigidFit(len(selected), rigid, filtered=True, seed=base["seed"])
            fitter.center = xyz[0].mean(axis=0)
            fitter.reference = xyz[0] - fitter.center
            samples = [fitter.frame(points, now, np.ones(len(selected), bool))
                       for points, now in zip(raw, times, strict=True)]
            fit_modes["known_shape"] = Poses(*(np.stack(column) for column in zip(*samples)))
        for mode, fit in fit_modes.items():
            centroid, rotation = pose_errors(fit, oracle)
            displacement, _, _ = comparison(fit, oracle, shape)
            three_d = np.linalg.norm(raw - xyz, axis=-1) * 1000
            pixel = np.linalg.norm(track - true_xy, axis=-1)
            for split, keep in splits(phase):
                row = dict(episode=record["file_name"], setting=stage, split=split, initialization=mode,
                           body_id=body_id, seed_frame=start, queries=len(selected), pnp_p95_px=projection_p95,
                           held_pct=float(fit.held[keep].mean() * 100),
                           coverage_pct=float(np.isfinite(three_d[keep]).mean() * 100))
                for key, value in (("pixel_px", pixel[keep][known_visibility[keep]]), ("point_mm", three_d[keep]),
                                   ("center_mm", centroid[keep]), ("model_mm", displacement[keep]),
                                   ("rotation_deg", rotation[keep])):
                    metric(row, key, value)
                summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/round3.yaml")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config, base, source = load_config(args.config)
    opts = config["simulation"]
    root, base_url, rows = candidates(config, base["seed"])
    previous = ROOT / config["results"] / "phase5_subset.json"
    prior_exclusions = []
    if previous.exists():
        former = json.loads(previous.read_text())
        if len(former["evaluated"]) == opts["count"]:
            rows = former["evaluated"]
            prior_exclusions = former["rejected"]
    flags, threshold, _ = selected_settings(config)
    noise = estimate_noise(config, base, source)
    tracker = OnlineTracker(ROOT / source["checkpoint"], base["step"])
    output, rejected, sample = [], list(prior_exclusions), []
    cache = ROOT / config["cache"] / ("sim3d_oracle" if opts["oracle_initialized_diagnostic"] else "sim3d_adaptive")
    cache.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        tracks = {r["house_id"]: pool.submit(fetch, f"{base_url}/{r['point_tracks_file']}",
                                            root / r["point_tracks_file"]) for r in rows}
        for record in rows:
            file = cache / f"{record['house_id']}_{record['episode']}.json"
            try:
                tracks[record["house_id"]].result()
                if file.exists():
                    measured = json.loads(file.read_text())
                else:
                    measured = simulate_one(record, root, base_url, config, base, noise, tracker, flags, threshold)
                    file.write_text(json.dumps(measured, allow_nan=False))
            except (ValueError, OSError, requests.RequestException) as exc:
                rejected.append(dict(**record, reason=str(exc)))
                print(f"Phase 5 excluded house {record['house_id']} {exc}", flush=True)
                continue
            output.extend(measured)
            sample.append(record)
            print(f"Phase 5 measured {len(sample)}/{opts['count']} house {record['house_id']}", flush=True)
            if len(sample) >= opts["count"]:
                break
    columns = (("initialization", "Initialization"), ("setting", "Stage"), ("split", "Split"),
               ("episodes", "Episodes"), ("pose_episodes", "Episodes with pose"),
               ("point_mm_p95", "Median episode point p95 mm"), ("center_mm_median", "Median episode T med mm"),
               ("center_mm_p95", "Median episode T p95 mm"), ("model_mm_p95", "Median episode model p95 mm"),
               ("rotation_deg_median", "Median episode R med °"), ("rotation_deg_p95", "Median episode R p95 °"),
               ("held_pct", "Median episode held %"))
    stages = []
    for initialization, setting in dict.fromkeys((r.get("initialization", "pipeline"), r["setting"]) for r in output):
        for split in ("all", "static", "moving"):
            group = [r for r in output if r["setting"] == setting and r["split"] == split
                     and r.get("initialization", "pipeline") == initialization]
            if group:
                stages.append(dict(initialization=initialization, setting=setting, split=split, episodes=len(group),
                                   pose_episodes=sum("center_mm_p95" in r for r in group), **{
                    key: float(np.median([r[key] for r in group if key in r]))
                    for key, _ in columns[5:] if any(key in r for r in group)
                }))
    (ROOT / config["results"] / "phase5_subset.json").write_text(json.dumps(
        dict(revision=opts["revision"], evaluated=sample, rejected=rejected), indent=2) + "\n")
    intro = write_results(config, base, source, "phase5_sim3d", f"Measured {len(sample)} third-person picks.",
                          output, [r["file_name"] for r in sample], dict(simulation=opts, noise=noise,
                          lifting=flags, threshold_mm=threshold, subset="phase5_subset.json"))
    save_md(config, "phase5_sim3d", "Phase 5 · True-3D simulation experiment", [
        intro, "[Subset file list and exclusions](phase5_subset.json)",
        "Each selected body starts stationary and lifts predominantly upward. Its semantic category is unverified because the release provides numeric body IDs. World-to-camera pose is recovered with PnP and validated via reprojection across the clip. The reference rigid poses come from the corresponding simulator 3D points.",
        "Depth is derived from frontmost visible track samples and nearest-pixel filling within 8 px. The body mask uses a hull of its visible projected points. Sparse simulated objects use 8–32 seeds at least 2 px inside the hull, using the same queries in every stage for that clip. Noise uses the robust SD of static real depth samples and draws signed mixed-surface offsets from the real edge-depth residual tail.",
        "True 3D isolates fit/filter error. True 2D with clean depth adds lifting. The noisy group adds sensor errors, and the two tracker groups expose sensitivity to 2D prediction.",
        "The pipeline rows include the regular initialization requirement. Known-shape rows initialize directly from simulator geometry to isolate the later fitting stage. Only episodes with a pose contribute to pose quantiles. The episode count and held-fit columns show the coverage loss.",
        table(stages, columns),
        "[RoboTrack-15M coordinate definitions and limitations](https://huggingface.co/datasets/allenai/RoboTrack-15M)",
    ])


if __name__ == "__main__":
    main()
