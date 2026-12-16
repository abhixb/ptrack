"""Rebuild and evaluate the camera3 CoTracker3 cup benchmark."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch
import yaml

from cup_metrics import Gates, fit_sequence, lift_tracks, phases
from cup_tracking import (
    ROOT, BootsTapNext, CupSegmenter, OnlineTracker, gold_tracks, read_episode, seed_queries, track_episode,
)


def save_arrays(path, **arrays):
    temporary = path.with_suffix(".part.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def load_gold(config):
    from tecompat import TrackEverything

    return TrackEverything.from_pretrained(
        config["gold_checkpoint"], revision=config["gold_revision"], geometry_backend="pi3",
    )


def prepare(config, name, episode, directory, baseline_only=False):
    directory.mkdir(parents=True, exist_ok=True)
    mask_path = directory / "masks.npz"
    seed_path = directory / "seed_mask.npz"
    if not seed_path.exists() or (not baseline_only and not mask_path.exists()):
        segmenter = CupSegmenter(config["sam2_model"], config["sam2_revision"])
        segmenter.start(episode.rgb.shape[1:3], config["cup_boxes"][name])
        first = segmenter.frame(episode.rgb[0])
        save_arrays(seed_path, mask=first)
        if not baseline_only:
            masks = np.stack([first, *(segmenter.frame(rgb) for rgb in episode.rgb[1:])])
            save_arrays(mask_path, masks=masks)
            print(f"{name}: SAM2 masks saved in {directory}", flush=True)
        del segmenter
        torch.cuda.empty_cache()
    return np.load(seed_path)["mask"]


def cached_tracks(config, directory, episode, xy, step):
    key = f"step{step}_" + xy.astype(np.int16).tobytes().hex()
    # A digest keeps cache filenames short even for 32-point queries.
    path = directory / f"co_{hashlib.sha256(key.encode()).hexdigest()[:16]}.npz"
    if not path.exists():
        model = OnlineTracker(ROOT / config["checkpoint"], step)
        uv, visible = track_episode(model, episode.rgb, xy)
        save_arrays(path, uv=uv, visible=visible, xy=xy)
    with np.load(path) as data:
        return data["uv"], data["visible"]


def cached_gold(config, directory, episode, query_sets, cache_name):
    path = directory / f"gold_{cache_name}.npz"
    xy = np.unique(np.concatenate(query_sets), axis=0)
    if not path.exists():
        model = load_gold(config)
        xyz, vis = gold_tracks(model, episode, xy)
        save_arrays(path, xy=xy, xyz=xyz, visible=vis)
        del model
        torch.cuda.empty_cache()
    with np.load(path) as data:
        if not np.array_equal(xy, data["xy"]):
            raise ValueError(f"Query set changed for {path}. Remove the stale cache and retry.")
        xyz, vis = data["xyz"], data["visible"]
    lookup = {tuple(point): i for i, point in enumerate(xy)}
    labels = []
    for points in query_sets:
        indices = [lookup[tuple(point)] for point in points]
        labels.append((xyz[:, indices], vis[:, indices]))
    return labels


def baseline(config, name, episode, directory):
    first = prepare(config, name, episode, directory, baseline_only=True)
    xy = seed_queries(episode.rgb[0], first, episode.depth[0], 32, "random", 0, config["seed"])
    uv, visible = cached_tracks(config, directory, episode, xy, 8)
    print(f"{name}: CoTracker3 baseline saved", flush=True)
    (gold, gold_vis), = cached_gold(config, directory, episode, [xy], "baseline")
    print(f"{name}: fp32 TrackEverything baseline saved", flush=True)
    return xy, uv, visible, gold, gold_vis


def run_stages(config, name, episode, directory, rows, diagnostics_only=False):
    from cup_evaluation import add_rows, alignment_artifacts, worst_crops

    xy, uv, visible, gold_xyz, gold_visible = baseline(config, name, episode, directory)
    first = prepare(config, name, episode, directory)
    with np.load(directory / "masks.npz") as data:
        masks = data["masks"]
    phase = phases(gold_xyz, gold_visible)
    base = lift_tracks(episode, masks, uv, visible, Gates())
    error, comparable = add_rows(
        rows, "baseline", 32, "random", 8, phase, base, uv, gold_xyz, gold_visible, episode, episode=name,
    )
    save_arrays(
        directory / "baseline_point_frames.npz", uv=uv, xyz=base.xyz, gold_xyz=gold_xyz,
        gold_uv=episode.project(gold_xyz), gold_visible=gold_visible, comparable=comparable, phase=phase,
        depth_m=base.depth_m, visible=visible, boundary_px=base.boundary_px, spread_mm=base.spread_mm,
        replaced=base.replaced, point_error_mm=error, seconds=episode.times, seed_xy=xy,
    )
    artifacts = ROOT / "outputs/cotracker"
    offsets = alignment_artifacts(artifacts / "alignment" / name, episode)
    rows.extend({"episode": name, "stage": "alignment", "frame_index": f, "edge_offset_px": offset}
                for f, offset in offsets)
    if name == "d3":
        specimens = worst_crops(artifacts / "d3_worst", episode, uv, gold_xyz, base, error, comparable)
        rows.extend({"episode": name, "stage": "worst_review", **specimen} for specimen in specimens)
    print(f"{name}: baseline diagnosis saved", flush=True)
    if diagnostics_only:
        return None

    options = config["rigid"]
    seed = config["seed"]
    strategies = ("spread", "texture")
    candidates = [(strategy, n) for strategy in strategies for n in config["points"]]
    interior = float(config["min_interior_px"])
    first_queries = [
        seed_queries(episode.rgb[0], first, episode.depth[0], 32, "random", margin, seed)
        for margin in (interior, interior / 1.5)
    ]
    samples = [
        seed_queries(episode.rgb[0], first, episode.depth[0], n, strategy, interior, seed)
        for strategy, n in candidates
    ]
    labels = cached_gold(config, directory, episode, first_queries + samples, "sweep")
    gold_pose_cache = {}

    def evaluate(stage, points, strategy, depth_gates, label, settings="", step=8, filtered=False, fit_options=None):
        uv, visible = cached_tracks(config, directory, episode, points, step)
        xyz_gold, vis_gold = label
        lifted = lift_tracks(episode, masks, uv, visible, depth_gates)
        poses = fit_sequence(lifted.xyz, fit_options or options, episode.times, filtered=filtered, seed=seed)
        if id(label) not in gold_pose_cache:
            gold_pose_cache[id(label)] = fit_sequence(xyz_gold, options, episode.times, visible=vis_gold, seed=seed)
        gold = gold_pose_cache[id(label)]
        add_rows(
            rows, stage, len(points), strategy, step, phase, lifted, uv, xyz_gold, vis_gold, episode,
            poses, gold, settings=settings, episode=name,
        )
        return poses, gold, lifted, uv

    def tune_gates(points, strategy, label, prefix=""):
        gates = Gates(visibility=True, jump_window_s=config["jump_window_s"])
        evaluate(f"{prefix}visibility", points, strategy, gates, label)
        for stage, attribute, config_key in (
            ("spread_gate", "spread_mm", "max_spread_mm"),
            ("temporal_gate", "jump_mm", "max_jump_mm"),
            ("mask_gate", "mask_px", "mask_dilation_px"),
        ):
            threshold = float(config[config_key])
            gates = replace(gates, **{attribute: threshold})
            poses, *_ = evaluate(f"{prefix}{stage}", points, strategy, gates, label, f"{attribute}={threshold:g}")
            if poses.held.mean() > 0.20:
                threshold *= 1.5
                gates = replace(gates, **{attribute: threshold})
                evaluate(f"{prefix}{stage}_retry", points, strategy, gates, label, f"{attribute}={threshold:g}")
        if episode.distortion is not None:
            gates = replace(gates, undistort=True)
            evaluate(f"{prefix}undistort", points, strategy, gates, label)
        return gates

    points, label = first_queries[0], labels[0]
    poses, *_ = evaluate("interior", points, "random", Gates(), label, f"{interior:g} px")
    if poses.held.mean() > 0.20:
        points, label = first_queries[1], labels[1]
        evaluate("interior_retry", points, "random", Gates(), label, f"{interior / 1.5:g} px")
    baseline_gates = tune_gates(points, "random", label)
    evaluate("rigid_fit_1hz", points, "random", baseline_gates, label, filtered=True,
             fit_options={**options, "min_cutoff_hz": 1.0, "beta": 0.5})
    evaluate("rigid_fit", points, "random", baseline_gates, label, filtered=True)

    sweep = {}
    for (strategy, n), sample, gold_label in zip(candidates, samples, labels[2:], strict=True):
        variant_gates = tune_gates(sample, strategy, gold_label, prefix="sweep_")
        poses, gold, lifted, uv = evaluate(
            "point_sweep", sample, strategy, variant_gates, gold_label, filtered=True,
        )
        sweep[strategy, n] = (sample, gold_label, poses, gold, lifted, uv, variant_gates)
    print(f"{name}: cumulative gates and point sweep complete", flush=True)
    return episode, directory, phase, sweep, evaluate


def select_points(rows, names):
    sweep = {
        (r["episode"], r["strategy"], r["n"]): r for r in rows
        if r.get("stage") == "point_sweep" and r.get("phase") == "all" and r.get("tag") == "all"
    }
    costs = []
    for strategy, n in sorted({(strategy, n) for _, strategy, n in sweep}):
        estimates = [sweep[name, strategy, n] for name in names]
        reference = [sweep[name, strategy, 32] for name in names]
        qualifies = all(
            estimate.get("translation_mm_median", np.inf) <= base.get("translation_mm_median", -np.inf) + 1
            and estimate.get("translation_mm_p95", np.inf) <= base.get("translation_mm_p95", -np.inf) + 3
            and estimate["held_pct"] <= 5
            for estimate, base in zip(estimates, reference, strict=True)
        )
        costs.append((
            not qualifies, n if qualifies else 32 - n,
            max(r["held_pct"] for r in estimates),
            max(r.get("translation_mm_p95", np.inf) for r in estimates),
            strategy, n,
        ))
    failed, _, _, _, strategy, n = min(costs)
    return strategy, n, not failed


def run_latency(config, name, result, rows, strategy, n, timing):
    from cup_replay import add_replay_rows, frame_indices, paced_replay

    episode, directory, phase, sweep, evaluate = result
    xy, label, _, _, _, _, gates = sweep[strategy, n]
    options = config["rigid"]
    half_rate = frame_indices(episode.times, 10)
    replay_directory = directory / "10hz"
    replay_episode = replace(
        episode, rgb=episode.rgb[half_rate], depth=episode.depth[half_rate], times=np.arange(len(half_rate)) / 10,
    )
    prepare(config, name, replay_episode, replay_directory)
    with np.load(replay_directory / "masks.npz") as data:
        replay_masks = data["masks"]
    xyz_gold, vis_gold = label
    replay_gold = fit_sequence(
        xyz_gold[half_rate], options, replay_episode.times, visible=vis_gold[half_rate], seed=config["seed"],
    )
    for step in config["steps"]:
        poses, gold, lifted, uv = evaluate("step_sweep", xy, strategy, gates, label, step=step, filtered=True)
        add_replay_rows(rows, name, n, strategy, step, 20, phase, gold, poses, episode.times, None)
        # Choose the final measured step below using the same rule across episodes.
        save_arrays(directory / f"final_step{step}.npz", uv=uv, depth_m=lifted.depth_m, fitted=poses.xyz,
                    fitted_held=poses.held, gold=gold.xyz, gold_held=gold.held)
        slow_uv, slow_visibility = cached_tracks(config, replay_directory, replay_episode, xy, step)
        slow_lift = lift_tracks(replay_episode, replay_masks, slow_uv, slow_visibility, gates)
        slow_poses = fit_sequence(
            slow_lift.xyz, options, replay_episode.times, filtered=True, seed=config["seed"],
        )
        add_replay_rows(rows, name, n, strategy, step, 10, phase[half_rate], replay_gold, slow_poses,
                        replay_episode.times, None)
        if timing:
            for hz in config["pace_hz"]:
                indices, paced_poses, replay = paced_replay(config, episode, name, xy, step, hz, gates)
                xyz_gold, vis_gold = label
                paced_gold = fit_sequence(
                    xyz_gold[indices], options, episode.times[indices], visible=vis_gold[indices], seed=config["seed"],
                )
                add_replay_rows(rows, name, n, strategy, step, hz, phase[indices], paced_gold, paced_poses,
                                np.arange(len(indices)) / hz, replay)
    print(f"{name}: tracker step sweep complete", flush=True)


def time_point_sweep(config, name, result, rows):
    from cup_replay import add_replay_rows, paced_replay

    episode, _, phase, sweep, _ = result
    for (strategy, n), (xy, label, *_, gates) in sweep.items():
        indices, poses, replay = paced_replay(config, episode, name, xy, 8, 20, gates)
        xyz, visible = label
        gold = fit_sequence(xyz[indices], config["rigid"], episode.times[indices], visible=visible[indices],
                            seed=config["seed"])
        add_replay_rows(rows, name, n, strategy, 8, 20, phase[indices], gold, poses,
                        np.arange(len(indices)) / 20, replay, stage="point_sweep_paced")


def fallback_needed(rows):
    fitted = {
        (r["episode"], r["step"]): r for r in rows
        if r.get("stage") == "step_sweep" and r.get("phase") == "all" and r.get("tag") == "all"
    }
    for row in rows:
        if row.get("stage") != "scheduled" or row.get("phase") != "all" or row.get("input_hz") != 10:
            continue
        episode, step = row["episode"], row["step"]
        if step == 8 or (episode, step) not in fitted or (episode, 8) not in fitted:
            continue
        base = fitted[episode, 8]
        raw = fitted[episode, step]
        degraded = (
            raw.get("translation_mm_p95", np.inf) > base.get("translation_mm_p95", np.inf) + 3
            or raw.get("rotation_deg_p95", np.inf) > base.get("rotation_deg_p95", np.inf) + 3
            or raw["held_pct"] > base["held_pct"] + 5
        )
        inaccurate_prediction = (
            row.get("predicted_translation_mm_p95", np.inf) > 15
            or row.get("predicted_rotation_deg_p95", np.inf) > 15
        )
        if degraded and inaccurate_prediction:
            return True
    return False


def run_fallback(config, name, result, rows, strategy, n, timing):
    from cup_evaluation import add_rows
    from cup_replay import add_replay_rows, frame_indices, paced_replay

    episode, directory, phase, sweep, _ = result
    xy, label, _, gold_pose, *_, gates = sweep[strategy, n]
    gold_xyz, gold_vis = label
    adapter = BootsTapNext(ROOT / config["fallback_checkpoint"])
    for hz in config["pace_hz"]:
        indices = np.arange(len(episode.rgb)) if hz == 20 else frame_indices(episode.times, hz)
        cache_dir = directory if hz == 20 else directory / "10hz"
        with np.load(cache_dir / "masks.npz") as data:
            masks = data["masks"]
        times = episode.times if hz == 20 else np.arange(len(indices)) / hz
        replay_episode = replace(episode, rgb=episode.rgb[indices], depth=episode.depth[indices], times=times)
        key = hashlib.sha256(xy.tobytes()).hexdigest()[:16]
        path = cache_dir / f"bootstapnext_{key}.npz"
        if path.exists():
            with np.load(path) as data:
                uv, visible = data["uv"], data["visible"]
        else:
            uv, visible = track_episode(adapter, replay_episode.rgb, xy)
            save_arrays(path, uv=uv, visible=visible, xy=xy)
        lifted = lift_tracks(replay_episode, masks, uv, visible, gates)
        poses = fit_sequence(lifted.xyz, config["rigid"], times, filtered=True, seed=config["seed"])
        gold = gold_pose if hz == 20 else fit_sequence(
            gold_xyz[indices], config["rigid"], times, visible=gold_vis[indices], seed=config["seed"],
        )
        add_rows(rows, "causal_fallback", n, strategy, 1, phase[indices], lifted, uv, gold_xyz[indices],
                 gold_vis[indices], replay_episode, poses, gold, episode=name, tracker="BootsTAPNext", input_hz=hz)
        add_replay_rows(rows, name, n, strategy, 1, hz, phase[indices], gold, poses, times, None,
                        tracker_name="BootsTAPNext")
        if timing:
            paced_indices, paced_poses, replay = paced_replay(config, episode, name, xy, 1, hz, gates, model=adapter)
            paced_gold = fit_sequence(
                gold_xyz[paced_indices], config["rigid"], episode.times[paced_indices], visible=gold_vis[paced_indices],
                seed=config["seed"],
            )
            add_replay_rows(rows, name, n, strategy, 1, hz, phase[paced_indices], paced_gold, paced_poses,
                            np.arange(len(paced_indices)) / hz, replay, tracker_name="BootsTAPNext")
    print(f"{name}: per-frame BootsTAPNext comparison complete", flush=True)


def finish_review(config, results, rows, strategy, n, qualified):
    from types import SimpleNamespace
    from cup_evaluation import overlay
    from cup_report import passes, write_report

    def rank(step):
        paced = [r for r in rows if r.get("stage") == "paced" and r.get("input_hz") == 10 and
                 r.get("step") == step and r.get("phase") == "all"]
        estimates = paced or [r for r in rows if r.get("stage") == "scheduled" and
                              r.get("step") == step and r.get("input_hz") == 10 and r.get("phase") == "all"]
        return (
            -sum(passes(r, 10) for r in paced),
            max(r.get("translation_mm_p95", np.inf) for r in estimates),
            max(r.get("rotation_deg_p95", np.inf) for r in estimates),
            max(r.get("held_pct", np.inf) for r in estimates),
            step,
        )

    step = min(config["steps"], key=rank)
    gate_details = []
    for name, result in results.items():
        gates = result[3][strategy, n][-1]
        gate_details.append(f"{name} {gates.spread_mm:g} mm / {gates.jump_mm:g} mm / {gates.mask_px:g} px")
    if "d3" in results:
        episode, directory, *_ = results["d3"]
        with np.load(directory / f"final_step{step}.npz") as data:
            overlay(ROOT / "outputs/cotracker/d3_overlay.mp4", episode, data["uv"],
                    SimpleNamespace(depth_m=data["depth_m"]),
                    SimpleNamespace(xyz=data["fitted"], held=data["fitted_held"]),
                    SimpleNamespace(xyz=data["gold"], held=data["gold_held"]))
    write_report(config, rows, (strategy, n, step, qualified, ", ".join(gate_details)))


def save_rows(rows, path):
    mandatory = ("episode", "stage", "n", "strategy", "step", "phase", "tag", "tag_value",
                 "input_hz", "throughput_fps", "sustained_fps", "dropped_frames",
                 "latency_s_median", "latency_s_p95", "held_age_s_p95")
    keys = list(dict.fromkeys([*mandatory, *(key for row in rows for key in row)]))
    temporary = path.with_suffix(".part")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "masks", "diagnose", "evaluate"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/realtime_cotracker.yaml")
    parser.add_argument("--episode", nargs="+", choices=["d1", "d2", "d3"])
    parser.add_argument("--pace-4090", action="store_true")
    args = parser.parse_args()
    if args.pace_4090 and (not torch.cuda.is_available() or "RTX 4090" not in torch.cuda.get_device_name()):
        parser.error("--pace-4090 requires an RTX 4090")
    config = yaml.safe_load(args.config.read_text())
    cv2.setNumThreads(1)
    names = list(args.episode or config["episodes"])
    from cup_report import write_report

    rows = [
        {
            "episode": name, "stage": "round1_historical", "n": 32, "step": 8, "phase": "all",
            "tag": "all", "tag_value": "all", "point_mm_median": med, "point_mm_p95": p95,
            "point_mm_max": worst, "invalid_point_frames": invalid, "throughput_fps": fps,
        }
        for name, fps, med, p95, worst, invalid in (
            ("d1", 115.2, 10.1, 32.6, 52, 0),
            ("d2", 115.8, 12.7, 33.9, 281, 824),
            ("d3", 116.9, 13.0, 200.9, 888, 1669),
        )
    ]
    results = {}
    for name in names:
        episode = read_episode(ROOT / config["episodes"][name])
        directory = ROOT / config["cache"] / name
        if args.mode == "baseline":
            baseline(config, name, episode, directory)
        elif args.mode == "masks":
            prepare(config, name, episode, directory)
        else:
            results[name] = run_stages(config, name, episode, directory, rows, args.mode == "diagnose")
            save_rows(rows, ROOT / "bench.csv")
            write_report(config, rows)
    if args.mode == "evaluate":
        strategy, n, qualified = select_points(rows, names)
        print(f"Selected {strategy}, {n} points. Point-count criteria met: {qualified}", flush=True)
        for name, result in results.items():
            if args.pace_4090:
                time_point_sweep(config, name, result, rows)
            run_latency(config, name, result, rows, strategy, n, args.pace_4090)
            save_rows(rows, ROOT / "bench.csv")
        if fallback_needed(rows):
            finish_review(config, results, rows, strategy, n, qualified)
            for name, result in results.items():
                run_fallback(config, name, result, rows, strategy, n, args.pace_4090)
                save_rows(rows, ROOT / "bench.csv")
        finish_review(config, results, rows, strategy, n, qualified)


if __name__ == "__main__":
    cli()
