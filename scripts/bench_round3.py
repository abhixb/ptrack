"""Round-3 RGB-D cup benchmark."""
import argparse
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import h5py
import numpy as np
import torch
import yaml

from bench_cotracker import cached_tracks, prepare
from cup_metrics import Gates, Lifted, Poses, RigidFit, fit_sequence, lift_tracks, pose_errors, sample_frame
from cup_replay import frame_indices, paced_replay, policy_outputs
from cup_tracking import Episode, ROOT, read_episode, seed_queries, update_schedule
from round3_measurement import comparison, jitter, registration, symmetry_axis


@dataclass
class Clip:
    name: str
    source: str
    episode: Episode
    masks: np.ndarray
    xy: np.ndarray
    uv: np.ndarray
    visible: np.ndarray
    ref_xyz: np.ndarray
    ref_visible: np.ndarray
    phase: np.ndarray
    indices: np.ndarray
    ref: Poses
    fixed_shape: np.ndarray


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load((ROOT / config["baseline"]).read_text())
    source = yaml.safe_load((ROOT / base["source_config"]).read_text())
    return config, base, source


def load_clip(config, base, source, name, hz, tracker="cotracker3"):
    path = source["episodes"][name]
    episode = read_episode(ROOT / path)
    directory = ROOT / source["cache"] / name
    first = prepare(source, name, episode, directory, baseline_only=(hz == 10))
    xy = seed_queries(episode.rgb[0], first, episode.depth[0], base["queries"], base["sampling"],
                      source["min_interior_px"], base["seed"])
    # The cached query union is the reference used in round 2.
    with np.load(directory / "gold_sweep.npz") as archive:
        lookup = {tuple(point): i for i, point in enumerate(archive["xy"])}
        ids = [lookup[tuple(point)] for point in xy]
        ref_xyz, ref_visible = archive["xyz"][:, ids], archive["visible"][:, ids]
    indices = np.arange(len(episode.rgb))
    phase = np.full(len(indices), "unknown", dtype="<U7")
    for label, intervals in config["intervals"][name].items():
        for start, end in intervals:
            phase[start:end] = label
    full_reference = fit_sequence(ref_xyz, base["rigid"], episode.times, ref_visible, seed=base["seed"])
    shape = full_reference.xyz[np.flatnonzero(~full_reference.held)[0]]
    shape = shape[np.isfinite(shape).all(axis=1)]
    if hz == 10:
        indices = frame_indices(episode.times, hz)
        episode = replace(episode, rgb=episode.rgb[indices], depth=episode.depth[indices],
                          times=np.arange(len(indices)) / hz)
        directory /= "10hz"
        prepare(source, name, episode, directory)
    with np.load(directory / "masks.npz") as archive:
        masks = archive["masks"]
    if tracker == "cotracker3":
        uv, visible = cached_tracks(source, directory, episode, xy, base["step"])
    elif tracker == "bootstapnext":
        digest = hashlib.sha256(xy.tobytes()).hexdigest()[:16]
        with np.load(directory / f"bootstapnext_{digest}.npz") as archive:
            uv, visible = archive["uv"], archive["visible"]
    else:
        raise ValueError(f"Unknown tracker {tracker}")
    ref_xyz, ref_visible = ref_xyz[indices], ref_visible[indices]
    reference = fit_sequence(ref_xyz, base["rigid"], episode.times, ref_visible, seed=base["seed"])
    return Clip(name, path, episode, masks, xy, uv, visible, ref_xyz, ref_visible, phase[indices],
                indices, reference, shape)


def shift_depth(depth, correction):
    if correction is None or not any(correction):
        return depth
    dx, dy = correction
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    return np.stack([cv2.warpAffine(frame, transform, frame.shape[::-1], flags=cv2.INTER_NEAREST)
                     for frame in depth])


def lift(clip, base, options, correction=None):
    changes = dict(base["lifting"])
    if "mask_mode" in options:
        changes["mask_px"] = -options["mask_mode"]
    for key in ("patch_in_mask", "edge_gate_px"):
        if key in options:
            changes[key] = options[key]
    residual = options.get("model_residual_gate", np.inf)
    gates = Gates(**changes, residual_mm=residual)
    episode = clip.episode
    if options.get("depth_registration_fix"):
        episode = replace(episode, depth=shift_depth(episode.depth, correction))
    if not np.isfinite(residual):
        return lift_tracks(episode, clip.masks, clip.uv, clip.visible, gates)
    # The current sample cannot affect its own gate.
    prior = RigidFit(len(clip.xy), base["rigid"], filtered=True, seed=base["seed"])
    last_depth = np.full(len(clip.xy), np.nan)
    last_time = np.full(len(clip.xy), -np.inf)
    rows = []
    for z, mask, xy, visible, now in zip(episode.depth, clip.masks, clip.uv, clip.visible, episode.times, strict=True):
        predicted = None if prior.reference is None else (prior.reference @ prior.rotation.T + prior.translation)[:, 2]
        frame = sample_frame(episode, z, mask, xy, visible, gates, now, last_depth, last_time, predicted)
        prior.frame(frame.xyz, now, np.ones(len(xy), bool))
        rows.append(frame)
    return Lifted(*(np.stack(column) for column in zip(*rows)))


def stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return {}
    return dict(n=len(values), median=float(np.quantile(values, .50)), p95=float(np.quantile(values, .95)),
                max=float(values.max()), sd=float(values.std(ddof=1)) if len(values) > 1 else 0.0)


def metric(row, prefix, values):
    row.update({f"{prefix}_{key}": val for key, val in stats(values).items()})


def splits(phase):
    yield "all", np.ones(len(phase), bool)
    for label in ("static", "moving", "unknown"):
        if np.any(phase == label):
            yield label, phase == label


def pose_rows(clip, base, lifted, setting, hz, threshold=None, cadence=None, split_axis=False):
    options = dict(base["rigid"])
    if threshold is not None:
        options["inlier_mm"] = threshold
    poses = fit_sequence(lifted.xyz, options, clip.episode.times, filtered=True, seed=base["seed"])
    schedule = list(update_schedule(len(clip.indices), *(cadence or (base["window"], base["step"]))))
    estimate, _ = policy_outputs(poses, clip.episode.times, schedule, predict=True)
    center, rotation = pose_errors(estimate, clip.ref)
    axis, residual, radius = symmetry_axis(clip.fixed_shape) if split_axis else (None, None, None)
    rms, tilt, spin = comparison(estimate, clip.ref, clip.fixed_shape, axis)
    output = []
    for label, keep in splits(clip.phase):
        row = dict(episode=clip.name, setting=setting, hz=hz, split=label, frames=int(keep.sum()),
                   held_pct=float(poses.held[keep].mean() * 100), inlier_ratio=float(poses.inlier_ratio[keep].mean()),
                   pose_coverage_pct=float(np.isfinite(center[keep]).mean() * 100))
        for key, value in (("center_mm", center), ("model_mm", rms), ("rotation_deg", rotation),
                           ("tilt_deg", tilt), ("spin_deg", spin)):
            metric(row, key, value[keep])
        if axis is not None:
            row.update(axis=axis.tolist(), cylinder_residual_mm=residual, cylinder_radius_mm=radius)
        output.append(row)
    return output, poses


def diagnose(clip, lifted, name):
    px = np.linalg.norm(clip.uv - clip.episode.project(clip.ref_xyz), axis=-1)
    depth = np.abs(lifted.depth_m - clip.ref_xyz[..., 2]) * 1000
    raw = np.linalg.norm(lifted.xyz - clip.ref_xyz, axis=-1) * 1000
    matched = clip.ref_visible & np.isfinite(px) & (clip.ref_xyz[..., 2] > 0)
    result = []
    for phase, keep in splits(clip.phase):
        edge = (lifted.boundary_px >= -3) & (lifted.boundary_px < 6)
        for region, scope in (("all", np.ones_like(edge)), ("edge", edge),
                              ("interior", lifted.boundary_px >= 6), ("outside", lifted.boundary_px < -3)):
            use = matched & keep[:, None] & scope
            if not use.any():
                continue
            comparable = use & np.isfinite(raw)
            row = dict(episode=clip.name, setting=name, split=phase, region=region, eligible=int(use.sum()),
                       paired=int(comparable.sum()), coverage_pct=float(comparable.sum() / use.sum() * 100))
            for key, values in (("pixel_all", px[use]), ("pixel_paired", px[comparable]),
                                ("depth_mm", depth[comparable]), ("raw_mm", raw[comparable])):
                metric(row, key, values)
            result.append(row)
    return result, raw, matched


def write_results(config, base, source, phase, description, rows, episode_names, options):
    dest = ROOT / config["results"]
    dest.mkdir(exist_ok=True)
    files = ["bench_round3.py", "cup_metrics.py", "cup_replay.py", "cup_tracking.py"]
    files.extend(sorted(path.name for path in (ROOT / "scripts").glob("round3_*.py")))
    manifest = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU",
        episodes={ep: source["episodes"].get(ep, ep) for ep in episode_names},
        seed=base["seed"], source_hashes={p: hashlib.sha256((ROOT / "scripts" / p).read_bytes()).hexdigest()
                                          for p in files},
        config=dict(baseline=base, inputs=source, dataset_revision=config["dataset_revision"], run=options),
    )
    path = dest / f"{phase}.json"
    path.write_text(json.dumps(dict(provenance=manifest, rows=rows), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return f"{description}\n\n[Run configuration and machine-readable results]({path.name})"


def table(rows, columns):
    header = ["| " + " | ".join(label for _, label in columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        values = [row.get(key, "—") for key, _ in columns]
        header.append("| " + " | ".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in values) + " |")
    return "\n".join(header)


def save_md(config, name, title, parts):
    (ROOT / config["results"] / f"{name}.md").write_text(f"# {title}\n\n" + "\n\n".join(parts) + "\n", encoding="utf-8")


POSE_COLUMNS = (
    ("episode", "Episode"), ("setting", "Configuration"), ("hz", "Hz"), ("split", "Split"),
    ("center_mm_median", "Centroid med mm"), ("center_mm_p95", "Centroid p95 mm"),
    ("model_mm_median", "Fixed model med mm"), ("model_mm_p95", "Fixed model p95 mm"),
    ("rotation_deg_median", "Rotation med °"), ("rotation_deg_p95", "Rotation p95 °"),
    ("held_pct", "Held %"), ("pose_coverage_pct", "Compared %"),
)


def phase0(config, base, source):
    jitters, poses, edges, calibrations = [], [], [], []
    edge_scores = []
    for name in source["episodes"]:
        clip = load_clip(config, base, source, name, 20)
        with h5py.File(ROOT / clip.source) as stream:
            camera = stream["camera_info/camera3"]
            original = json.loads(stream["metadata/intrinsics_json"].asstr()[()])["camera3"]
            calibrations.append(dict(episode=name, serial=str(camera.attrs["serial"]),
                model=clip.episode.model, coefficients=clip.episode.coeffs.tolist(),
                agrees_with_embedded_json=np.array_equal(clip.episode.coeffs, original["coeffs"]),
                fx=float(clip.episode.K[0, 0]), fy=float(clip.episode.K[1, 1])))
        pose, fitted = pose_rows(clip, base, lift(clip, base, {}), "baseline_r2", 20)
        poses.extend(pose)
        for begin, end in config["intervals"][name]["static"]:
            for label, series in (("TrackEverything reference", clip.ref), ("CoTracker3 fit", fitted)):
                index = np.arange(len(clip.indices))
                keep = (index >= begin) & (index < end)
                translation, rotation = jitter(series, keep)
                row = dict(episode=name, interval=f"{begin}–{end - 1}", series=label,
                           held_pct=float(series.held[keep].mean() * 100))
                metric(row, "translation_mm", translation)
                metric(row, "rotation_deg", rotation)
                jitters.append(row)
        region = config["registration"][name]
        for frame in region["frames"]:
            for obj in ("cup", "bowl"):
                result = registration(clip.episode.rgb[frame], clip.episode.depth[frame], region[obj])
                if result:
                    edge_scores.append((name, obj, result.pop("scores"), result.pop("shifts")))
                    edges.append(dict(episode=name, frame=frame, object=obj, **result))
        clip10 = load_clip(config, base, source, name, 10)
        poses.extend(pose_rows(clip10, base, lift(clip10, base, {}), "baseline_r2", 10)[0])
        print(f"Phase 0 {name} measured", flush=True)
    correction = None
    validation = []
    shifts = edge_scores[0][3]
    for name in source["episodes"]:
        scores = [scores for ep, _, scores, _ in edge_scores if ep != name]
        index = int(np.argmin(np.mean(scores, axis=0)))
        for obj in ("cup", "bowl"):
            held = [scores for ep, target, scores, _ in edge_scores if ep == name and target == obj]
            if held:
                gain = float(np.mean([score[shifts.index((0, 0))] - score[index] for score in held]))
                validation.append(dict(episode=name, object=obj, shift=str(shifts[index]), gain_px=gain))
    if len(validation) == 6 and len({row["shift"] for row in validation}) == 1 and min(
        row["gain_px"] for row in validation
    ) >= .25:
        index = int(np.argmin(np.mean([item[2] for item in edge_scores], axis=0)))
        correction = list(shifts[index])
    run = dict(intervals=config["intervals"], registration=config["registration"], proposed_shift=correction,
               shift_validation=validation, calibration=calibrations)
    intro = write_results(config, base, source, "phase0_measurement", "Measured on the reconstructed episodes.",
                          jitters + poses + edges, list(source["episodes"]), run)
    save_md(config, "phase0_measurement", "Phase 0 · Measurement audit", [
        intro,
        "The measured round-2 baseline used a four-frame runtime window at step 2. The 16-frame value describes the trained positional embedding. The baseline preserves the prior runner and its reported scores.",
        "Static intervals were reviewed from RGB before scoring. Translation jitter is distance from the interval mean. Rotation jitter is geodesic distance from the mean orientation. SD is sample standard deviation of those distances. The jitter uses successful fits.",
        table(jitters, (("episode", "Episode"), ("interval", "RGB frames"), ("series", "Series"),
            ("translation_mm_n", "Samples"), ("translation_mm_sd", "T SD mm"), ("translation_mm_p95", "T p95 mm"),
            ("rotation_deg_sd", "R SD °"), ("rotation_deg_p95", "R p95 °"), ("held_pct", "Held %"))),
        "The fixed-model metric reports RMS displacement of the same centered model points under both poses. It includes rotation-induced point displacement. The original centroid metric is shown alongside it.",
        table([row for row in poses if row["split"] != "unknown"], POSE_COLUMNS),
        "Registration uses nearest RGB edges in cup and bowl rim neighborhoods. Each shift minimizes a clipped edge-distance loss. The held-out check requires a consistent shift and an improvement of at least 0.25 px for both rims across the three held-out episodes.",
        table(edges, (("episode", "Episode"), ("frame", "Frame"), ("object", "Rim"), ("mean_px", "Mean px"),
                     ("p95_px", "p95 px"), ("dx", "dx"), ("dy", "dy"), ("improvement_px", "Fit gain px"))),
        table(validation, (("episode", "Held-out episode"), ("object", "Rim"), ("shift", "Proposed shift"),
                           ("gain_px", "Held-out gain px"))),
        f"Phase 1 registration correction is {correction if correction is not None else 'unselected'}. The edge-distance measurement combines registration, occlusion and rim-edge ambiguity.",
        "All three HDF5 calibration groups and their embedded source JSON report inverse Brown–Conrady and five zero coefficients for serial 233722072756. Zeros are plausible for rectified depth and some RealSense RGB models. The exact camera model and RGB rectification state remain unverified. [RealSense projection documentation](https://dev.realsenseai.com/docs/projection-texture-mapping-and-occlusion-with-intel-realsense-depth-cameras/)",
    ])


def phase1(config, base, source):
    path = ROOT / config["results"] / "phase0_measurement.json"
    correction = json.loads(path.read_text())["provenance"]["config"]["run"]["proposed_shift"]
    grid = config["lifting_grid"]
    options = {"baseline_r2": {}}
    for key in ("mask_mode", "patch_in_mask", "edge_gate_px", "model_residual_gate"):
        options.update({f"{key}={value}": {key: value} for value in grid[key]})
    if correction and grid["depth_registration_fix"]:
        options["depth_registration_fix"] = {"depth_registration_fix": True}
    raw_rows, scoring = [], {}

    def evaluate_raw(name, clip, lifted, baseline_raw=None):
        rows, raw, matched = diagnose(clip, lifted, name)
        raw_rows.extend(rows)
        if baseline_raw is not None:
            cap = stats(baseline_raw[matched]).get("p95", 100)
            errors = np.where(np.isfinite(raw), np.minimum(raw, cap), cap)
            scoring.setdefault(name, []).append(float(np.mean(errors[matched])))
        return raw

    clips = {name: load_clip(config, base, source, name, 20) for name in source["episodes"]}
    raw_base = {name: evaluate_raw("baseline_r2", clip, lift(clip, base, {})) for name, clip in clips.items()}
    for setting, flags in options.items():
        if setting != "baseline_r2":
            for name, clip in clips.items():
                evaluate_raw(setting, clip, lift(clip, base, flags, correction), raw_base[name])
    winners = {}
    for setting in sorted(scoring, key=lambda name: np.mean(scoring[name])):
        key, value = next(iter(options[setting].items()))
        winners.setdefault(key, value)
    options["combined"] = winners
    for name, clip in clips.items():
        evaluate_raw("combined", clip, lift(clip, base, winners, correction), raw_base[name])
    shortlist = sorted(scoring, key=lambda name: np.mean(scoring[name]))[:grid["shortlist"]]
    if "combined" not in shortlist:
        shortlist[-1] = "combined"
    opts = dict(trials=options, shortlist=shortlist, depth_registration_shift=correction,
                penalty_scores={name: float(np.mean(value)) for name, value in scoring.items()})
    write_results(config, base, source, "phase1_diagnosis", "Raw diagnosis completed before final pose fitting.",
                  raw_rows, list(clips), opts)
    print(f"Phase 1 raw diagnosis saved. Pose shortlist {shortlist}", flush=True)
    pose = []
    for hz in (10, 20):
        samples = clips if hz == 20 else {name: load_clip(config, base, source, name, hz) for name in clips}
        for name in ["baseline_r2", *shortlist]:
            for clip in samples.values():
                result, _ = pose_rows(clip, base, lift(clip, base, options[name], correction), name, hz)
                pose.extend(result)
    def rank(setting):
        group = [r for r in pose if r["setting"] == setting and r["split"] == "all" and r["hz"] == 10]
        return max(max(r.get("model_mm_p95", np.inf) / 15, r.get("rotation_deg_p95", np.inf) / 15,
                       r["held_pct"] / 5) for r in group)
    best = min(["baseline_r2", *shortlist], key=rank)
    opts["best"] = best
    intro = write_results(config, base, source, "phase1_lifting", f"The measured Phase 1 pose candidate was **{best}**.",
                          pose, list(clips), opts)
    raw_columns = (("episode", "Episode"), ("setting", "Configuration"), ("region", "Region"),
        ("coverage_pct", "Coverage %"), ("pixel_all_median", "2D med px"), ("pixel_all_p95", "2D p95 px"),
        ("depth_mm_median", "Depth med mm"), ("depth_mm_p95", "Depth p95 mm"),
        ("raw_mm_median", "3D med mm"), ("raw_mm_p95", "3D p95 mm"))
    save_md(config, "phase1_lifting", "Phase 1 · Depth lifting", [
        intro,
        "The raw diagnosis preceded full pose replay. Depth and 3D errors require a valid lift. Coverage reports the comparable proportion. Pose fits were run for the shortlist and baseline.",
        "Candidates were ranked by mean clipped 3D error with missing lifts charged the baseline p95 for that episode. The pose shortlist includes the combined trial. The residual gate uses the previous successful fit as a depth prior.",
        "[Raw diagnosis with static and moving splits and all mask regions](phase1_diagnosis.json)",
        table([r for r in raw_rows if r["split"] == "all" and r["region"] != "outside"], raw_columns),
        table([r for r in pose if r["hz"] == 10 and r["split"] != "unknown"], POSE_COLUMNS),
    ])
    print(f"Phase 1 selected {best}", flush=True)


def phase2(config, base, source):
    previous = json.loads((ROOT / config["results"] / "phase1_lifting.json").read_text())
    selected = previous["provenance"]["config"]["run"]
    flags = selected["trials"][selected["best"]]
    rows = []
    for name in source["episodes"]:
        for hz in (10, 20):
            clip = load_clip(config, base, source, name, hz)
            lifted = lift(clip, base, flags, selected["depth_registration_shift"])
            for threshold in config["ransac_mm"]:
                results, _ = pose_rows(clip, base, lifted, f"{threshold:g} mm", hz, threshold, split_axis=True)
                rows.extend(results)
        print(f"Phase 2 {name} measured", flush=True)
    def rank(threshold):
        label = f"{threshold:g} mm"
        return max(max(r.get("model_mm_p95", np.inf) / 15, r.get("rotation_deg_p95", np.inf) / 15,
                       r["held_pct"] / 5) for r in rows
                   if r["setting"] == label and r["hz"] == 10 and r["split"] == "all")
    best = min(config["ransac_mm"], key=rank)
    intro = write_results(config, base, source, "phase2_rotation", f"Selected **{best:g} mm** for further comparison.",
                          rows, list(source["episodes"]), dict(lifting=flags, ransac_mm=config["ransac_mm"], selected=best))
    save_md(config, "phase2_rotation", "Phase 2 · Rotation error", [
        intro,
        "A robust circular-cylinder fit to the fixed initialized shape estimates the cup axis. Tilt is the axis-direction difference. Spin is the shortest twist about that axis in the relative rotation. Partial and non-cylindrical surface samples limit axis accuracy.",
        table([r for r in rows if r["hz"] == 10 and r["split"] != "unknown"], POSE_COLUMNS + (
            ("tilt_deg_median", "Tilt med °"), ("tilt_deg_p95", "Tilt p95 °"), ("spin_deg_median", "Spin med °"),
            ("spin_deg_p95", "Spin p95 °"), ("cylinder_residual_mm", "Cylinder residual mm"))),
        "The acceptance target continues to use full geodesic rotation. A tilt-only target requires a task-level decision about axial orientation.",
    ])


def phase3(config, base, source):
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    if "RTX 4090" not in gpu:
        intro = write_results(config, base, source, "phase3_timing_4090",
                              f"**Blocked.** CUDA exposes {gpu}. No RTX 4090 timing was collected.",
                              [], list(source["episodes"]), dict(rates_hz=base["rates_hz"], status="blocked"))
        save_md(config, "phase3_timing_4090", "Phase 3 · RTX 4090 paced baseline", [
            intro, "On the RTX 4090, run the phase3 command in scripts/bench_round3.py.",
            "The gate remains 10 Hz sustained with zero drops, p95 latency at most 0.30 s, and p95 observation age at most 0.30 s.",
        ])
        return
    source = {**source, "rigid": base["rigid"], "seed": base["seed"]}
    rows = []
    for name in source["episodes"]:
        episode = read_episode(ROOT / source["episodes"][name])
        mask = prepare(source, name, episode, ROOT / source["cache"] / name, baseline_only=True)
        xy = seed_queries(episode.rgb[0], mask, episode.depth[0], base["queries"], base["sampling"],
                          source["min_interior_px"], base["seed"])
        for hz in base["rates_hz"]:
            _, _, timing = paced_replay(source, episode, name, xy, base["step"], hz, Gates(**base["lifting"]))
            row = dict(episode=name, hz=hz, sustained_fps=timing["processed"] / max(
                timing["processed"] / hz, timing["wall_seconds"]), drops=len(timing["latency"]) - timing["processed"],
                peak_vram_mib=timing["peak_vram_mib"], headroom_mib=timing["headroom_mib"])
            metric(row, "latency_s", timing["latency"])
            metric(row, "age_s", timing["age"])
            row["passed"] = (row["sustained_fps"] >= hz and row["drops"] == 0 and
                             row.get("latency_s_p95", np.inf) <= .30 and row.get("age_s_p95", np.inf) <= .30)
            rows.append(row)
            print(f"Phase 3 {name} {hz} Hz pass {row['passed']}", flush=True)
    intro = write_results(config, base, source, "phase3_timing_4090", "Paced results from the RTX 4090.",
                          rows, list(source["episodes"]), dict(rates_hz=base["rates_hz"], status="measured"))
    save_md(config, "phase3_timing_4090", "Phase 3 · RTX 4090 paced baseline", [intro, table(rows, (
        ("episode", "Episode"), ("hz", "Input Hz"), ("sustained_fps", "Sustained Hz"), ("drops", "Drops"),
        ("latency_s_median", "Latency p50 s"), ("latency_s_p95", "Latency p95 s"), ("latency_s_max", "Latency max s"),
        ("age_s_median", "Age p50 s"), ("age_s_p95", "Age p95 s"), ("age_s_max", "Age max s"),
        ("peak_vram_mib", "Peak MiB"), ("headroom_mib", "Headroom MiB"), ("passed", "Timing passed"),
    ))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["phase0", "phase1", "phase2", "phase3"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/round3.yaml")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    globals()[args.phase](*load_config(args.config))


if __name__ == "__main__":
    main()
