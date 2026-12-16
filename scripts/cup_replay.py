"""Causal paced replay including frame ingestion, SAM2, CoTracker3, lifting, and rigid fit."""
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from cup_metrics import Poses, RigidFit, pose_errors, sample_frame, summarize
from cup_tracking import CupSegmenter, OnlineTracker, ROOT, update_schedule


def frame_indices(recorded_times, hz):
    targets = np.arange(0, recorded_times[-1] + 0.5 / hz, 1 / hz)
    right = np.clip(np.searchsorted(recorded_times, targets), 1, len(recorded_times) - 1)
    left = right - 1
    nearest = np.where(targets - recorded_times[left] <= recorded_times[right] - targets, left, right)
    return np.unique(nearest)


def predict_pose(older, newer, time):
    older_t, older_r, older_p = older
    newer_t, newer_r, newer_p = newer
    factor = (time - newer_t) / (newer_t - older_t)
    step = Rotation.from_matrix(newer_r @ older_r.T).as_rotvec() * factor
    return Rotation.from_rotvec(step).as_matrix() @ newer_r, newer_p + (newer_p - older_p) * factor


def policy_outputs(poses, times, schedule, predict):
    """Model window scheduling without wall-clock timing. Uses no observation from a later arrival."""
    history = []
    rotations = np.full_like(poses.rotation, np.nan)
    translations = np.full_like(poses.translation, np.nan)
    xyz = np.full_like(poses.xyz, np.nan)
    held = np.ones(len(times), dtype=bool)
    predicted = np.zeros(len(times), dtype=bool)
    updates = {end - 1: (first_new, end) for _, first_new, end in schedule}
    for i, now in enumerate(times):
        if i in updates:
            first_new, end = updates[i]
            for j in range(first_new, end):
                if not poses.held[j]:
                    history.append(j)
        if not history:
            continue
        last = history[-1]
        rotations[i], translations[i], xyz[i] = poses.rotation[last], poses.translation[last], poses.xyz[last]
        held[i] = i != last
        if predict and held[i] and len(history) >= 2:
            earlier = history[-2]
            rotations[i], translations[i] = predict_pose(
                (times[earlier], poses.rotation[earlier], poses.translation[earlier]),
                (times[last], poses.rotation[last], poses.translation[last]), now,
            )
            centered = (poses.xyz[last] - poses.translation[last]) @ poses.rotation[last]
            xyz[i] = centered @ rotations[i].T + translations[i]
            predicted[i] = True
    return Poses(rotations, translations, held, np.zeros(len(times)), xyz), predicted


def paced_replay(config, episode, name, xy, step, hz, gates, model=None):
    device_name = torch.cuda.get_device_name()
    if "RTX 4090" not in device_name:
        raise RuntimeError(f"4090 timings requested. CUDA reports {device_name}.")
    indices = frame_indices(episode.times, hz)
    rgb = episode.rgb[indices]
    depth = episode.depth[indices]
    tracker = model if model is not None else OnlineTracker(ROOT / config["checkpoint"], step)
    schedule = {
        end - 1: (start, new, end)
        for start, new, end in update_schedule(len(rgb), tracker.window, tracker.step)
    }
    segmenter = CupSegmenter(config["sam2_model"], config["sam2_revision"]) if np.isfinite(gates.mask_px) else None
    tracker.start(rgb[0], xy)
    tracker.update(rgb[:tracker.window])
    if tracker.window == 1 and len(rgb) > 1:
        tracker.update(rgb[1:2])
    tracker.start(rgb[0], xy)
    if segmenter is not None:
        segmenter.start(rgb.shape[1:3], config["cup_boxes"][name])
        segmenter.frame(rgb[0])
        segmenter.start(rgb.shape[1:3], config["cup_boxes"][name])
    fit = RigidFit(len(xy), config["rigid"], filtered=True, seed=config["seed"])
    masks = {}
    recent = []
    latencies = np.full(len(rgb), np.nan)
    age = np.full(len(rgb), np.nan)
    policy_latency = np.full(len(rgb), np.nan)
    pose_rows = []
    last_depth = np.full(len(xy), np.nan)
    last_time = np.full(len(xy), -np.inf)
    empty_mask = np.zeros(depth.shape[1:], dtype=bool)
    arrivals = np.arange(len(rgb)) / hz
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    free, _ = torch.cuda.mem_get_info()
    initial_reserved = torch.cuda.memory_reserved()
    start_time = time.perf_counter()
    work_seconds = np.zeros(len(rgb))
    for i, received in enumerate(arrivals):
        wait = start_time + received - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        work_start = time.perf_counter()
        if segmenter is not None:
            masks[i] = segmenter.frame(rgb[i])
        update = schedule.get(i)
        if update is not None:
            start, first_new, end = update
            uv, vis = tracker.update(rgb[start:end])
            for j in range(first_new, end):
                lifted = sample_frame(
                    episode, depth[j], masks.pop(j, empty_mask), uv[j - start], vis[j - start], gates,
                    arrivals[j], last_depth, last_time,
                )
                result = fit.frame(lifted.xyz, arrivals[j], np.ones(len(xy), dtype=bool))
                pose_rows.append(result)
                if not result[2]:
                    recent.append((arrivals[j], result[0], result[1]))
                    recent = recent[-2:]
        if len(recent) == 2 and recent[-1][0] < received:
            predict_pose(*recent, received)
        elapsed = time.perf_counter() - start_time
        work_seconds[i] = time.perf_counter() - work_start
        policy_latency[i] = elapsed - received
        if update is not None:
            latencies[first_new:end] = elapsed - arrivals[first_new:end]
        if np.isfinite(fit.latest_time):
            age[i] = elapsed - fit.latest_time
    return indices, Poses(*(np.stack(column) for column in zip(*pose_rows))), {
        "latency": latencies, "age": age, "policy_latency": policy_latency,
        "processed": len(pose_rows), "wall_seconds": elapsed, "work_seconds": work_seconds,
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
        "headroom_mib": (free + initial_reserved - torch.cuda.max_memory_reserved()) / 2**20,
    }


def add_replay_rows(rows, name, n, strategy, step, hz, phase, gold, poses, recorded_times, timing,
                    tracker_name="CoTracker3", stage=None):
    window = 2 * step if tracker_name == "CoTracker3" else step
    schedule = list(update_schedule(len(recorded_times), window, step))
    held, _ = policy_outputs(poses, recorded_times, schedule, predict=False)
    outputs, predicted = policy_outputs(poses, recorded_times, schedule, predict=True)
    t, r = pose_errors(outputs, gold)
    ht, hr = pose_errors(held, gold)
    for part in ("all", "static", "moving", "unknown"):
        keep = np.ones(len(phase), bool) if part == "all" else phase == part
        if not keep.any():
            continue
        row = {
            "episode": name, "stage": stage or ("paced" if timing else "scheduled"), "n": n, "strategy": strategy,
            "tracker": tracker_name,
            "step": step, "input_hz": hz, "phase": part, "tag": "all", "tag_value": "all",
            "frames": int(keep.sum()),
            "held_pct": float(poses.held[keep].mean() * 100),
            "policy_without_pose_pct": float((~np.isfinite(outputs.translation[keep, 0])).mean() * 100),
            "predicted_frames": int((predicted & keep).sum()), "pose_comparable_frames": int(np.isfinite(t[keep]).sum()),
            **summarize(t[keep], "translation_mm"), **summarize(r[keep], "rotation_deg"),
            **summarize(t[keep & predicted], "predicted_translation_mm"),
            **summarize(r[keep & predicted], "predicted_rotation_deg"),
            **summarize(ht[keep & predicted], "same_frames_held_translation_mm"),
            **summarize(hr[keep & predicted], "same_frames_held_rotation_deg"),
        }
        if timing:
            row.update(
                **summarize(timing["latency"][keep], "latency_s"),
                **summarize(timing["policy_latency"][keep], "policy_latency_s"),
                **summarize(timing["age"][keep], "held_age_s"),
                throughput_fps=keep.sum() / timing["work_seconds"][keep].sum(),
            )
            if part == "all":
                row.update(
                    sustained_fps=timing["processed"] / max(timing["wall_seconds"], len(keep) / hz),
                    dropped_frames=len(keep) - timing["processed"],
                )
        rows.append(row)
