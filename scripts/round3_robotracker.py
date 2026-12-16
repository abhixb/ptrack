"""RoboTracker prefix-only pose adapter and official RoboTrack-Bench metrics."""
import argparse
from collections import deque
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import torch

from bench_cotracker import save_arrays
from bench_round3 import (POSE_COLUMNS, ROOT, lift, load_clip, load_config, metric,
                          paced_replay, pose_rows, save_md, table, write_results)
from cup_metrics import Gates
from cup_tracking import OnlineTracker, track_episode


class CausalRoboTracker:
    """Keep the original anchor and refine targets in a past-only feature window."""
    step = 1
    window = 1

    def __init__(self, config):
        from robotrack.eval_alltracker import IMAGE_SIZE, load_model

        self.model = load_model(str(ROOT / config["checkpoint"]))
        self.device = next(self.model.parameters()).device
        self.height, self.width = IMAGE_SIZE
        self.history = config["history_frames"]
        self.iterations = config["iterations"]
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]

    def start(self, rgb, xy):
        h, w = rgb.shape[:2]
        self.scale = np.array([(self.width - 1) / (w - 1), (self.height - 1) / (h - 1)], np.float32)
        self.seed_xy = xy.copy()
        seeds = torch.as_tensor(xy * self.scale, device=self.device).round().long()
        self.x = seeds[:, 0].clamp(0, self.width - 1)
        self.y = seeds[:, 1].clamp(0, self.height - 1)
        self.anchor = None
        self.frames = deque(maxlen=self.history)
        self.flow = None
        self.conf = None

    @torch.inference_mode()
    def update(self, rgb):
        if len(rgb) != 1:
            raise ValueError("Expected one RGB frame per causal update")
        image = cv2.resize(rgb[0], (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        video = torch.from_numpy(image).to(self.device).permute(2, 0, 1)[None].float() / 255
        feature = self.model.get_fmaps((video - self.mean) / self.std, 1, 1, None, False)
        if self.anchor is None:
            self.anchor = feature
            return self.seed_xy[None], np.ones((1, len(self.x)), dtype=bool)
        self.frames.append(feature)
        offsets = torch.stack(tuple(self.frames), dim=1)
        if self.flow is None:
            _, _, h, w = feature.shape
            flow = feature.new_zeros((1, 2, h, w))
            conf = torch.zeros_like(flow)
        else:
            flow = torch.cat([self.flow, self.flow[-1:]], dim=0)[-len(self.frames):]
            conf = torch.cat([self.conf, self.conf[-1:]], dim=0)[-len(self.frames):]
        full_flow, full_conf, self.flow, self.conf, _ = self.model.forward_window(
            self.anchor, offsets, conf, iters=self.iterations, flows8=flow, is_training=False,
        )
        changes = full_flow[-1][-1, :, self.y, self.x].T
        confidence = full_conf[-1][-1, :, self.y, self.x].sigmoid().prod(dim=0)
        xy = (changes + torch.stack((self.x, self.y), dim=-1)).cpu().numpy() / self.scale
        return xy[None], (confidence >= .6).cpu().numpy()[None]


def selected_settings(config):
    dest = ROOT / config["results"]
    p1 = json.loads((dest / "phase1_lifting.json").read_text())["provenance"]["config"]["run"]
    p2 = json.loads((dest / "phase2_rotation.json").read_text())["provenance"]["config"]["run"]
    return p2["lifting"], p2["selected"], p1["depth_registration_shift"]


def lookup_scores(cache):
    if cache.exists():
        return [json.loads(line) for line in cache.read_text().splitlines() if line]
    return []


def score_benchmark(config, base, source, kind, limit=None):
    from robotrack import bench, evaluate, eval_alltracker

    args = config["robotracker"]
    directory = ROOT / args["benchmark"]
    metadata = {}
    index = directory / "metadata.jsonl"
    if index.exists():
        for line in index.read_text().splitlines():
            item = json.loads(line)
            clip = item.get("clip") or Path(item["video"]).parent.name
            metadata[clip] = item
    if limit is None:
        folders = bench.list_clips(directory, skip_missing_egoexo4d=True)
    else:
        folders = sorted(path.parent for path in directory.glob("*/video.mp4")
                         if (path.parent / "point_tracks.npz").is_file())
    cache = ROOT / config["cache"] / f"robotrack_{kind}_scores.jsonl"
    processed = {r["clip"] for r in lookup_scores(cache)}
    if kind == "robotracker":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = True
        model = eval_alltracker.load_model(str(ROOT / args["checkpoint"]))

        def track(rgb, xy, queries):
            return eval_alltracker.track(model, rgb, xy, queries)
    else:
        step = base["step"] if kind == "cotracker3_step2" else 8
        model = OnlineTracker(ROOT / source["checkpoint"], step)

        def track(rgb, xy, queries):
            uv = np.zeros((len(rgb), len(xy), 2), np.float32)
            vis = np.zeros((len(rgb), len(xy)), bool)
            for start in np.unique(queries):
                which = queries == start
                uv[start:, which], vis[start:, which] = track_episode(model, rgb[start:], xy[which])
            return uv, vis.astype(np.float32)
    if limit is not None:
        droid = [p for p in folders if "droid" in str(metadata.get(p.name, {})).lower()]
        others = [p for p in folders if p not in droid]
        def recorded_length(path):
            return metadata.get(path.name, {}).get("frames", 0)

        picked = lookup_scores(ROOT / config["cache"] / "robotrack_robotracker_scores.jsonl")
        if kind != "robotracker" and picked:
            chosen = {row["clip"] for row in picked[:limit]}
            folders = [path for path in folders if path.name in chosen]
        else:
            droid = sorted(droid, key=recorded_length)
            others = sorted(others, key=recorded_length)
            folders = droid[:limit // 2] + others[:limit - min(len(droid), limit // 2)]
    for folder in folders:
        if folder.name in processed:
            continue
        clip = bench.load_clip(folder, eval_alltracker.IMAGE_SIZE)
        try:
            scores, _, _ = evaluate.evaluate_clip(track, clip, eval_alltracker.IMAGE_SIZE)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{kind} {folder.name}: CUDA memory exhausted", flush=True)
            continue
        row = dict(clip=folder.name, tracker=kind, points=int(clip.tracks.shape[1]), frames=len(clip.frames),
                   source=metadata.get(folder.name, {}).get("source", ""), **scores)
        with cache.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"{kind} {folder.name} AJ {100 * scores['aj']:.2f}", flush=True)


def run_pose(config, base, source):
    args = config["robotracker"]
    flags, threshold, correction = selected_settings(config)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    model = CausalRoboTracker(args)
    rows = []
    on_4090 = "RTX 4090" in torch.cuda.get_device_name()
    for name in source["episodes"]:
        for hz in (10, 20):
            for label, tracker, cadence in (
                ("CoTracker3", "cotracker3", (4, 2)),
                ("BootsTAPNext", "bootstapnext", (1, 1)),
                ("RoboTracker causal", "cotracker3", (1, 1)),
            ):
                clip = load_clip(config, base, source, name, hz, tracker)
                if label == "RoboTracker causal":
                    dest = ROOT / config["cache"] / f"causal_robo_{name}_{hz}hz.npz"
                    if not dest.exists():
                        tracks, visible = track_episode(model, clip.episode.rgb, clip.xy)
                        save_arrays(dest, uv=tracks, visible=visible)
                    with np.load(dest) as data:
                        clip = replace(clip, uv=data["uv"], visible=data["visible"])
                    if on_4090:
                        options = {**source, "rigid": {**base["rigid"], "inlier_mm": threshold}, "seed": base["seed"]}
                        gates = Gates(**base["lifting"], patch_in_mask=flags.get("patch_in_mask", False))
                        _, _, timing = paced_replay(options, clip.episode, name, clip.xy, 1, hz, gates, model=model)
                        entry = dict(episode=name, hz=hz, stage="timing", sustained_fps=timing["processed"] / max(
                            timing["processed"] / hz, timing["wall_seconds"]), drops=len(timing["latency"]) - timing["processed"],
                            peak_vram_mib=timing["peak_vram_mib"], headroom_mib=timing["headroom_mib"])
                        metric(entry, "latency_s", timing["latency"])
                        metric(entry, "age_s", timing["age"])
                        rows.append(entry)
                result, _ = pose_rows(clip, base, lift(clip, base, flags, correction), label, hz, threshold, cadence)
                rows.extend(result)
            print(f"Phase 4 {name} {hz} Hz pose comparisons saved", flush=True)
        write_results(config, base, source, "phase4_pose", "Causal cup-pose comparison.", rows,
                      list(source["episodes"]), dict(robotracker=args, lifting=flags, inlier_mm=threshold))
    report(config, base, source)


def report(config, base, source):
    cache = ROOT / config["cache"]
    directory = ROOT / config["results"]
    pose_path = directory / "phase4_pose.json"
    pose = json.loads(pose_path.read_text())["rows"] if pose_path.exists() else []
    rows, means = [], []
    bench_root = ROOT / config["robotracker"]["benchmark"]
    metadata = {}
    index = bench_root / "metadata.jsonl"
    if index.exists():
        for line in index.read_text().splitlines():
            item = json.loads(line)
            metadata[item.get("clip") or Path(item["video"]).parent.name] = item
    for tracker in ("robotracker", "cotracker3_step2", "cotracker3_step8"):
        found = lookup_scores(cache / f"robotrack_{tracker}_scores.jsonl")
        rows.extend(found)
        for subset, selected in (
            ("Evaluated public clips", found),
            ("DROID Franka", [r for r in found if "droid" in str(metadata.get(r["clip"], {})).lower()]),
        ):
            if selected:
                means.append(dict(tracker=tracker, subset=subset, clips=len(selected),
                                  aj=100 * float(np.mean([r["aj"] for r in selected])),
                                  d_avg=100 * float(np.mean([r["d_avg"] for r in selected])),
                                  oa=100 * float(np.mean([r["oa"] for r in selected]))))
    args = config["robotracker"]
    revision = subprocess.check_output(["git", "-C", "third_party/robotrack", "rev-parse", "HEAD"], text=True).strip()
    intro = write_results(config, base, source, "phase4_robotracker", f"RoboTrack source pinned at {revision}.",
                          rows + pose, list(source["episodes"]), dict(robotracker=args, revisions=revision,
                          evaluated_clip_lists={m: [r["clip"] for r in rows if r["tracker"] == m]
                              for m in ("robotracker", "cotracker3_step2", "cotracker3_step8")}))
    timing = [r for r in pose if r.get("stage") == "timing"]
    causal_check = directory / "phase4_causality.json"
    if causal_check.exists():
        intro += "\n\nThe identical five-frame prefix produced bit-identical outputs when three future frames were replaced. [Causality check](phase4_causality.json)"
    save_md(config, "phase4_robotracker", "Phase 4 · RoboTracker candidate", [
        intro,
        "The released evaluation uses a bidirectional temporal update within each window. The pose adapter encodes each arrival once, keeps the original seed frame as anchor, and refines the current frame with up to four observed target frames. It publishes only the current frame. It introduces zero frames of algorithmic lookahead. GPU processing delay requires paced replay.",
        "RoboTrack-Bench uses the upstream metric implementation in TAP-Vid first mode. The RoboTracker scores use the official offline evaluation. CoTracker3 scores preserve its own online window and use each query’s first visible frame. The 42 separately distributed Ego-Exo4D videos are required for a full 307-clip result. [RoboTrack source and benchmark protocol](https://github.com/allenai/robotrack)",
        table(means, (("tracker", "Tracker"), ("subset", "Subset"), ("clips", "Clips"), ("aj", "AJ"),
                      ("d_avg", "Position accuracy"), ("oa", "Occlusion accuracy"))),
        "The published all-clip AJ is 63.40 for offline RoboTracker and 61.82 for online CoTracker3. The respective DROID AJ values are 63.16 and 61.76. [Published results](https://github.com/allenai/robotrack#4-evaluation-on-robotrack-bench)",
        "Cup comparison uses the same queries, lifting and rigid-fit settings across trackers.",
        table([r for r in pose if r.get("split") not in (None, "unknown") and r["hz"] == 10], POSE_COLUMNS),
        "RTX 4090 timing is pending." if not timing else table(timing, (
            ("episode", "Episode"), ("hz", "Hz"), ("sustained_fps", "Sustained Hz"), ("drops", "Drops"),
            ("latency_s_median", "Latency p50 s"), ("latency_s_p95", "Latency p95 s"),
            ("latency_s_max", "Latency max s"), ("age_s_median", "Age p50 s"), ("age_s_p95", "Age p95 s"),
            ("age_s_max", "Age max s"), ("peak_vram_mib", "Peak MiB"), ("headroom_mib", "Headroom MiB"),
        )),
    ])


def check_causality(config, base, source):
    from cup_tracking import read_episode

    model = CausalRoboTracker(config["robotracker"])
    episode = read_episode(ROOT / source["episodes"]["d1"])
    rgb = episode.rgb[:8]
    changed = rgb.copy()
    changed[5:] = 0
    xy = np.array([[285, 156], [302, 168], [293, 186]], dtype=np.float32)
    original, visibility = track_episode(model, rgb, xy)
    changed_uv, changed_visibility = track_episode(model, changed, xy)
    unchanged = np.array_equal(original[:5], changed_uv[:5]) and np.array_equal(
        visibility[:5], changed_visibility[:5])
    assert unchanged and not np.array_equal(original[5:], changed_uv[5:])
    write_results(config, base, source, "phase4_causality", "Prefix-invariance check passed.",
                  [dict(prefix_frames=5, changed_future_frames=3, identical_prefix=unchanged)],
                  ["d1"], config["robotracker"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pose", "report", "causality", "robotracker", "cotracker3_step2", "cotracker3_step8"])
    parser.add_argument("--config", default=ROOT / "configs/round3.yaml")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    config, base, source = load_config(args.config)
    if args.mode == "pose":
        run_pose(config, base, source)
    elif args.mode == "report":
        report(config, base, source)
    elif args.mode == "causality":
        check_causality(config, base, source)
    else:
        score_benchmark(config, base, source, args.mode, args.limit)
        report(config, base, source)


if __name__ == "__main__":
    main()
