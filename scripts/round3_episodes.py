"""Enumerate and extend the real camera3 evaluation across clutter conditions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tarfile

import cv2
import numpy as np
import requests
from urllib3.exceptions import HTTPError

from bench_cotracker import cached_gold, cached_tracks, prepare, save_arrays
from bench_round3 import (POSE_COLUMNS, ROOT, lift, load_config, pose_rows, save_md, splits,
                          table, write_results)
from cup_metrics import phases, pose_errors
from cup_replay import policy_outputs
from cup_tracking import read_episode, seed_queries, update_schedule
from fetch_cup_episodes import BASE, TASK
from round3_measurement import comparison
from round3_robotracker import selected_settings
from round3_sim import fetch
from round3_tar_ranges import discover, download_member


def catalogue(config):
    opts = config["episode_expansion"]
    url = (f"https://huggingface.co/datasets/mzxuan/real_world_data_annotated/resolve/"
           f"{opts['catalogue_revision']}/metadata/episodes.jsonl")
    dest = ROOT / config["cache"] / "cup_episode_catalogue.jsonl"
    fetch(url, dest)
    entries = [json.loads(line) for line in dest.read_text().splitlines()]
    return sorted((r for r in entries if r["task"] == "put_cup_in_bowl" and r["condition"] in opts["conditions"]),
                  key=lambda row: (row["condition"], row["episode_number"]))


def write_inventory(config, base, source, status=None):
    opts = config["episode_expansion"]
    entries = catalogue(config)
    intro = write_results(config, base, source, "phase6_inventory", f"Catalogued {len(entries)} camera3 recordings.",
                          entries, [row["source_episode"] for row in entries],
                          dict(catalogue_revision=opts["catalogue_revision"], per_condition=opts["per_condition"]))
    sections = [intro]
    if status is not None:
        sections.append(status)
    for condition in opts["conditions"]:
        rows = [row for row in entries if row["condition"] == condition]
        sections.append(f"## {condition} · {len(rows)} recordings")
        sections.append(table(rows, (("source_episode", "Source directory"), ("source_hdf5_filename", "HDF5"),
                                    ("frames", "Camera3 frames"))))
    save_md(config, "phase6_inventory", "Phase 6 · Episode inventory", sections)
    return entries


def extract_first_members(config, condition, ranges=False):
    """Stream only until the requested set of HDF5 members has been extracted."""
    opts = config["episode_expansion"]
    required = opts["per_condition"]
    base_dir = ROOT / "data/round3_episodes" / condition
    base_dir.mkdir(parents=True, exist_ok=True)
    original = ROOT / "data/cup_bench" / f"{condition}.hdf5"
    baseline = base_dir / "episode5.hdf5"
    if not baseline.exists():
        baseline.symlink_to(original)
    existing = set(base_dir.glob("episode*.hdf5"))
    if len(existing) >= required:
        return sorted(existing)
    url = f"{BASE}/{TASK}/{condition}/{TASK}_{condition}.tar"
    if ranges:
        candidates = discover(url, {path.name for path in existing})
        print(f"Phase 6 {condition} located {len(candidates)} extra HDF5 archive members", flush=True)
        for offset, member in candidates[:required - len(existing)]:
            existing.add(download_member(url, base_dir, offset, member))
        if len(existing) >= required:
            return sorted(existing)
    resume = base_dir / "archive_offset"
    for attempt in range(3):
        start = int(resume.read_text()) if resume.exists() else 0
        headers = {"Range": f"bytes={start}-"} if start else {}
        try:
            with requests.get(url, params={"round3": f"first-five-{start}"}, headers=headers,
                              stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                if start and (response.status_code != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {start}-")):
                    raise IOError(f"Archive range was ignored at offset {start}")
                if not start and response.status_code != 200:
                    raise IOError(f"Unexpected initial archive HTTP status {response.status_code}")
                with tarfile.open(fileobj=response.raw, mode="r|", bufsize=1 << 20) as archive:
                    for member in archive:
                        if not member.isfile() or not member.name.endswith(".hdf5"):
                            continue
                        target = base_dir / Path(member.name).name
                        if target not in existing:
                            temporary = target.with_suffix(".part")
                            with archive.extractfile(member) as stream, temporary.open("wb") as handle:
                                shutil.copyfileobj(stream, handle, length=1 << 20)
                            if temporary.stat().st_size != member.size:
                                raise IOError(f"Partial HDF5 {member.name}")
                            temporary.replace(target)
                            existing.add(target)
                            print(f"Phase 6 {condition} {target.name} stored", flush=True)
                        resume.write_text(str(start + archive.offset))
                        if len(existing) >= required:
                            return sorted(existing)
                break
        except (requests.RequestException, HTTPError, OSError, tarfile.TarError) as exc:
            if attempt == 2:
                raise
            print(f"Phase 6 {condition} archive read interrupted at offset {start}. {exc}", flush=True)
    return sorted(existing)


def cup_box(path, episode):
    hsv = cv2.cvtColor(episode.rgb[0], cv2.COLOR_RGB2HSV)
    hue, sat, value = hsv.transpose(2, 0, 1)
    blue = ((hue >= 90) & (hue <= 116) & (sat >= 120) & (value >= 55)).astype(np.uint8)
    blue[:106] = 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(blue)
    candidates = [
        i for i in range(1, n)
        if 300 <= stats[i, cv2.CC_STAT_AREA] <= 7000 and 24 <= stats[i, 2] <= 95
        and 22 <= stats[i, 3] <= 100 and stats[i, 1] + stats[i, 3] >= 160
    ]
    if not candidates:
        raise ValueError(f"No compact saturated-blue cup candidate in {path}")
    bx, by, w, h, _ = stats[max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])]
    H, W = episode.rgb.shape[1:3]
    return [int(max(0, bx - 6)), int(max(0, by - 6)), int(min(W - 1, bx + w + 6)),
            int(min(H - 1, by + h + max(6, w // 3)))]


def stage_candidates(config, base, source, ranges=False):
    opts = config["episode_expansion"]
    with ThreadPoolExecutor(max_workers=len(opts["conditions"])) as pool:
        downloads = {condition: pool.submit(extract_first_members, config, condition, ranges)
                     for condition in opts["conditions"]}
        files = {condition: future.result() for condition, future in downloads.items()}
    rows = describe_files(source, files)
    dest = ROOT / config["results"] / "phase6_sample.json"
    dest.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


def describe_files(source, files):
    rows = []
    for condition, paths in files.items():
        for path in paths:
            if path.name == "episode5.hdf5":
                box = source["cup_boxes"][condition]
            else:
                box = cup_box(path, read_episode(path))
            rows.append(dict(condition=condition, episode=path.stem, path=str(path.relative_to(ROOT)), cup_box=box))
    return rows


def bootstrap(groups, rng, reps):
    groups = [array for array in groups if np.isfinite(array).any()]
    if not groups:
        return None
    cleaned = [array[np.isfinite(array)] for array in groups]
    values = np.empty(reps)
    for i in range(reps):
        pick = rng.integers(len(cleaned), size=len(cleaned))
        values[i] = np.quantile(np.concatenate([cleaned[j] for j in pick]), .95)
    return dict(p95=float(np.quantile(np.concatenate(cleaned), .95)),
                ci_low=float(np.quantile(values, .025)), ci_high=float(np.quantile(values, .975)), episodes=len(cleaned))


def evaluate(config, base, source, available=False):
    from bench_round3 import load_clip

    opts = config["episode_expansion"]
    dest = ROOT / config["results"]
    sample_path = dest / "phase6_sample.json"
    if available:
        sample_path = dest / "phase6_sample_available.json"
        files = {
            condition: sorted((ROOT / "data/round3_episodes" / condition).glob("episode*.hdf5"))
            for condition in opts["conditions"]
        }
        samples = describe_files(source, files)
        sample_path.write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    else:
        samples = json.loads(sample_path.read_text()) if sample_path.exists() else stage_candidates(config, base, source)
    flags, threshold, correction = selected_settings(config)
    settings = (
        ("baseline_r2", {}, base["rigid"]["inlier_mm"]),
        ("in-mask median", flags, threshold),
    )
    cache = ROOT / config["cache"] / "expanded"
    cache.mkdir(exist_ok=True)
    rows, series, marked = [], {}, []
    expanded_source = {**source, "episodes": {}}
    for entry in samples:
        condition, path = entry["condition"], entry["path"]
        label = f"{condition}/{entry['episode']}"
        expanded_source["episodes"][label] = path
        local = cache / label.replace("/", "_")
        local.mkdir(exist_ok=True)
        scores, errors = local / "scores.json", local / "errors.npz"
        if scores.exists() and errors.exists() and (local / "occlusion.json").exists():
            rows.extend(json.loads(scores.read_text()))
            with np.load(errors) as data:
                series[label] = {key: data[key] for key in data.files}
            marked.extend(json.loads((local / "occlusion.json").read_text()))
            continue
        if entry["episode"] == "episode5":
            clip = load_clip(config, base, source, condition, 10)
            clip = clip.__class__(label, clip.source, clip.episode, clip.masks, clip.xy, clip.uv, clip.visible,
                                  clip.ref_xyz, clip.ref_visible, clip.phase, clip.indices, clip.ref, clip.fixed_shape)
        else:
            full = read_episode(ROOT / path)
            new_source = {**source, "episodes": {label: path}, "cup_boxes": {label: entry["cup_box"]},
                          "cache": str(cache)}
            directory = cache / label
            first = prepare(new_source, label, full, directory, baseline_only=True)
            xy = seed_queries(full.rgb[0], first, full.depth[0], base["queries"], base["sampling"],
                              source["min_interior_px"], base["seed"])
            ((xyz, vis),) = cached_gold(new_source, directory, full, [xy], "sweep")
            labels = phases(xyz, vis)
            intervals = {}
            for phase in ("static", "moving"):
                bounds = np.flatnonzero(np.diff(np.r_[False, labels == phase, False]))
                intervals[phase] = bounds.reshape(-1, 2).tolist()
            clip = load_clip({**config, "intervals": {label: intervals}}, base, new_source, label, 10)
        episode_rows, episode_series = [], {}
        for setting, flags_for_setting, radius in settings:
            lifted = lift(clip, base, flags_for_setting, correction)
            result, fits = pose_rows(clip, base, lifted, setting, 10, radius)
            estimate, _ = policy_outputs(fits, clip.episode.times, update_schedule(
                len(clip.indices), base["window"], base["step"]), predict=True)
            centroid, rotation = pose_errors(estimate, clip.ref)
            fixed, _, _ = comparison(estimate, clip.ref, clip.fixed_shape)
            episode_rows.extend(result)
            for split, keep in splits(clip.phase):
                for key, value in (("centroid", centroid), ("model", fixed), ("rotation", rotation)):
                    episode_series[f"{setting}|{split}|{key}"] = value[keep]
        occlusion = []
        if condition == "d2":
            # Low support is a review cue. A human-reviewed interval is available for the seed recording.
            for j, frame in enumerate(clip.indices):
                occlusion.append(dict(episode=label, frame=int(frame),
                    co_visible_fraction=float(clip.visible[j].mean()), reference_visible_fraction=float(clip.ref_visible[j].mean()),
                    low_visibility_review_cue=bool(clip.visible[j].mean() < .65 or clip.ref_visible[j].mean() < .65)))
        save_arrays(errors, **episode_series)
        (local / "occlusion.json").write_text(json.dumps(occlusion))
        scores.write_text(json.dumps(episode_rows, allow_nan=False))
        rows.extend(episode_rows)
        series[label] = episode_series
        marked.extend(occlusion)
        print(f"Phase 6 {label} scored", flush=True)
    summary = []
    rng = np.random.default_rng(base["seed"])
    for key in sorted({key for errors in series.values() for key in errors}):
        setting, split, metric = key.split("|")
        estimate = bootstrap([item[key] for item in series.values() if key in item], rng,
                             opts["bootstrap_replicates"])
        if estimate:
            summary.append(dict(setting=setting, split=split, metric=metric, **estimate))
    review_intervals = opts.get("d2_review_intervals", {})
    for row in marked:
        intervals = review_intervals.get(row["episode"])
        row["reviewed_gripper_occlusion"] = None if intervals is None else any(
            first <= row["frame"] < last for first, last in intervals)
    (dest / "phase6_d2_occlusion.json").write_text(json.dumps(
        dict(review_intervals=review_intervals, sampled_frames=marked), indent=2) + "\n", encoding="utf-8")
    counts = {condition: sum(item["condition"] == condition for item in samples) for condition in opts["conditions"]}
    full_sample = min(counts.values()) >= opts["per_condition"]
    intro = write_results(config, base, expanded_source, "phase6_episodes",
                          f"{'Expanded' if full_sample else 'Partial'} real-camera3 replay. " +
                          ", ".join(f"{key} {value}" for key, value in counts.items()) + ".",
                          rows + summary, list(expanded_source["episodes"]), dict(settings=settings, sample=samples,
                          bootstrap_replicates=opts["bootstrap_replicates"], full_sample=full_sample,
                          d2_review_intervals=review_intervals))
    save_md(config, "phase6_episodes", "Phase 6 · Expanded camera3 episodes", [
        intro, f"[Full inventory](phase6_inventory.md) · [Sample list]({sample_path.name}) · [d2 review cues](phase6_d2_occlusion.json)",
        "Confidence intervals resample whole episodes with replacement and compute the pooled frame p95 in each replicate. Additional episode splits follow reference centroid motion. The original three episode splits were reviewed from RGB.",
        "The d2 file records visually marked gripper-overlap intervals in original camera3 frame numbers and visibility cues for the sampled frames. Automatic cues indicate frames for review.",
        table([r for r in rows if r["split"] != "unknown"], POSE_COLUMNS),
        table(summary, (("setting", "Configuration"), ("split", "Split"), ("metric", "Metric"),
            ("episodes", "Episodes"), ("p95", "Pooled p95"), ("ci_low", "95% CI low"), ("ci_high", "95% CI high"))),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inventory", "fetch", "evaluate"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/round3.yaml")
    parser.add_argument("--available", action="store_true")
    parser.add_argument("--ranges", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config, base, source = load_config(args.config)
    if args.mode == "inventory":
        write_inventory(config, base, source)
    elif args.mode == "fetch":
        write_inventory(config, base, source)
        stage_candidates(config, base, source, args.ranges)
    else:
        evaluate(config, base, source, args.available)


if __name__ == "__main__":
    main()
