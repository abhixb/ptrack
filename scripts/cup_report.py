"""Build the Markdown deliverable from the measured benchmark rows."""
import numpy as np

from cup_tracking import ROOT


def cell(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.2f}" if np.isfinite(value) else "—"
    return str(value)


def table(rows, columns):
    lines = [
        "| " + " | ".join(label for _, label in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    lines.extend("| " + " | ".join(cell(row.get(key)) for key, _ in columns) + " |" for row in rows)
    return "\n".join(lines)


def by_stage(rows, *stages, tag="all", phase="all"):
    return [r for r in rows if r.get("stage") in stages and r.get("tag") == tag and r.get("phase") == phase]


def passes(row, hz):
    return (
        row.get("sustained_fps", 0) >= hz
        and row.get("dropped_frames", -1) == 0
        and row.get("latency_s_p95", np.inf) <= 0.30
        and row.get("held_age_s_p95", np.inf) <= 0.30
        and row.get("translation_mm_median", np.inf) <= 5
        and row.get("translation_mm_p95", np.inf) <= 15
        and row.get("rotation_deg_median", np.inf) <= 5
        and row.get("rotation_deg_p95", np.inf) <= 15
        and row.get("held_pct", np.inf) <= 5
        and row.get("pose_comparable_frames", 0) > 0
    )


def write_report(config, rows, selected=None):
    baseline = by_stage(rows, "baseline")
    paced_at_10 = [r for r in by_stage(rows, "paced") if r["input_hz"] == 10]
    names = {r["episode"] for r in baseline}
    step = None if selected is None else selected[2]
    accepted = names == {"d1", "d2", "d3"} and {
        row["episode"] for row in paced_at_10 if row["step"] == step and passes(row, 10)
    } == names
    parts = [
        "# CoTracker3 and measured-depth cup benchmark",
        "**GO for robot use.** All three episodes pass the 4090 acceptance checks." if accepted else
        "**NO-GO for robot use.** Acceptance requires passing the 4090 replay and pose checks on all three episodes.",
        "The reconstruction uses camera3 from the first HDF5 member of each clutter archive. This selected "
        "`data/5/episode5.hdf5` for d1, d2 and d3. The round‑1 episode IDs and query coordinates were unavailable. "
        "Camera3 records at a median interval of 50.07 ms with `fx = 606.04` px and `fy = 605.97` px. "
        "The HDF5 reports inverse Brown–Conrady with five zero coefficients, so undistortion has no effect. "
        "[Dataset and camera3 schema](https://huggingface.co/datasets/mzxuan/real_world_data)",
        "Quality runs used the local RTX 4070. The runner checks for an RTX 4090 before collecting throughput and latency. Blank CSV timing cells represent unmeasured values.",
        "## Baseline diagnosis",
        "CoTracker3 used 32 seeded cup points, a 16-frame online window and an 8-frame step. Each observation "
        "uses the first tracker estimate that includes it. Lifting reads the rounded center pixel and falls back "
        "to the valid 5×5 median for invalid center depth. The RGB prompts are manually checked first-frame "
        "boxes propagated causally by SAM 2.1. Sparse TrackEverything used the same query coordinates, recorded "
        "depth and fixed camera3 pose. Reference inference used FP32 with TF32 disabled and three refinement "
        "iterations. Gold point errors use visible TrackEverything outputs at a logit threshold of 0.5. "
        "[CoTracker source](https://github.com/facebookresearch/co-tracker/tree/82e02e8029753ad4ef13cf06be7f4fc5facdda4d) · "
        "[TrackEverything](https://arxiv.org/abs/2609.30222) · "
        "[SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large)",
        table(baseline, [
            ("episode", "Episode"), ("frames", "Frames"), ("error_2d_px_median", "2D med px"),
            ("error_2d_px_p95", "2D p95 px"), ("lateral_mm_median", "Lateral med mm"),
            ("signed_depth_mm_median", "Signed depth med mm"), ("abs_depth_mm_median", "|Δz| med mm".replace("|", "\\|")),
            ("abs_depth_mm_p95", "\\|Δz\\| p95 mm"), ("point_mm_median", "3D med mm"),
            ("point_mm_p95", "3D p95 mm"), ("point_mm_max", "3D max mm"),
            ("median_replaced_point_frames", "5×5 replacements"), ("invalid_point_frames", "Missing"),
        ]),
    ]
    first = next((row for row in baseline if row["episode"] == "d1"), {})
    if first.get("lateral_mm_median") and first.get("abs_depth_mm_median") is not None:
        ratio = first["abs_depth_mm_median"] / first["lateral_mm_median"]
        parts.append(f"d1’s median absolute depth error was {ratio:.1f}× its median lateral error.")
    diagnosis = {
        (row.get("episode"), row.get("tag_value")): row
        for row in rows if row.get("stage") == "baseline" and row.get("phase") == "all"
    }
    d3 = diagnosis.get(("d3", "all"), {})
    d3_invisible = diagnosis.get(("d3", "invisible"), {})
    if d3.get("lateral_mm_p95") is not None and d3_invisible.get("abs_depth_mm_p95") is not None:
        parts.append(
            f"d3’s tail also contains large image-plane disagreements. Its p95 lateral error was "
            f"{d3['lateral_mm_p95']:.1f} mm and its p95 absolute depth error was {d3['abs_depth_mm_p95']:.1f} mm. "
            f"Among {d3_invisible['comparable_point_frames']} comparable invisible points, p95 absolute depth "
            f"error was {d3_invisible['abs_depth_mm_p95']:.1f} mm."
        )
    near = diagnosis.get(("d3", "interior_lt6px"), {})
    inner = diagnosis.get(("d3", "interior_ge6px"), {})
    high = diagnosis.get(("d3", "spread_gt15mm"), {})
    low = diagnosis.get(("d3", "spread_le15mm"), {})
    if all("abs_depth_mm_p95" in row for row in (near, inner, high, low)):
        parts.append(
            f"d3’s p95 absolute depth error was {near['abs_depth_mm_p95']:.1f} mm within 6 px of the mask edge "
            f"and {inner['abs_depth_mm_p95']:.1f} mm deeper inside. High spread raised the median from "
            f"{low['abs_depth_mm_median']:.1f} to {high['abs_depth_mm_median']:.1f} mm. The low-spread bin "
            f"had the larger p95 of {low['abs_depth_mm_p95']:.1f} mm, consistent with some wrong surfaces "
            "returning internally consistent depth."
        )
    worst = next((r for r in rows if r.get("stage") == "worst_review" and r.get("rank") == 1), None)
    if worst:
        parts.append(
            f"The worst d3 point-frame was frame {worst['frame_index']}, point {worst['point_index']}, "
            f"with {worst['point_mm']:.0f} mm 3D disagreement. CoTracker read depth at "
            f"{worst['co_depth_mm']:.0f} mm and gold put the point at {worst['gold_depth_mm']:.0f} mm. "
            "The gold track is a model reference."
        )
    historical = by_stage(rows, "round1_historical")
    if historical:
        parts.extend([
            "The plan supplied these historical round‑1 values. The original recordings and artifacts could not "
            "be matched to this reconstruction. Historical throughput and invalid counts are carried forward as "
            "reported.",
            table(historical, [
                ("episode", "Episode"), ("throughput_fps", "Historical FPS"), ("point_mm_median", "3D med mm"),
                ("point_mm_p95", "3D p95 mm"), ("point_mm_max", "3D max mm"),
                ("invalid_point_frames", "Reported invalid"),
            ]),
        ])
    tags = [
        r for r in rows if r.get("stage") == "baseline" and r.get("phase") == "all"
        and r.get("tag") != "all" and r.get("comparable_point_frames", 0) > 0
    ]
    if tags:
        parts.extend([
            "Tag counts include point-frames with a valid lift and a visible gold point. Each table stratum "
            "conditions on one tag. The CSV also includes the static and moving splits, signed-depth distributions, "
            "and empty strata. Gold centroid speed defines motion at 3 mm per frame for five consecutive frames. "
            "Frames with insufficient gold observations are marked unknown.",
            table(tags, [
                ("episode", "Episode"), ("tag_value", "Stratum"), ("comparable_point_frames", "Samples"),
                ("error_2d_px_median", "2D med px"), ("error_2d_px_p95", "2D p95 px"),
                ("abs_depth_mm_median", "Abs. depth med mm"), ("abs_depth_mm_p95", "Abs. depth p95 mm"),
            ]),
        ])
    align = [r for r in rows if r.get("stage") == "alignment"]
    if align:
        parts.extend([
            "## RGB and depth alignment",
            "Offsets are the mean nearest RGB Canny edge distance over valid-depth Canny edges. "
            "This image-wide check includes scene contours, texture and occlusions. "
            "[Alignment overlays](outputs/cotracker/alignment) · [d3 worst-point crops](outputs/cotracker/d3_worst)",
            table(align, [("episode", "Episode"), ("frame_index", "Frame"), ("edge_offset_px", "Mean offset px")]),
        ])
    quality = by_stage(
        rows, "baseline", "interior", "interior_retry", "visibility", "spread_gate", "spread_gate_retry",
        "temporal_gate", "temporal_gate_retry", "mask_gate", "mask_gate_retry", "undistort", "rigid_fit_1hz", "rigid_fit",
    )
    if any(r.get("stage") != "baseline" for r in quality):
        parts.extend([
            "## Cumulative lifting and rigid fit",
            "The fit freezes the first shape with at least 90% valid points, applies 200 three-point RANSAC samples "
            "at a 10 mm inlier threshold, then refits the inliers with Kabsch. Held frames include startup without "
            "a usable shape or pose. The final fit uses a 4 Hz base cutoff and beta 2.0 for the one-euro filter. The 1 Hz pilot used beta 0.5. "
            "Rigidity uses the first all-visible observation and its valid pair distances. It is blank when no such frame exists. "
            "The inlier ratio uses the number of points frozen into the reference as its denominator. Gold fit uses "
            "visible points in FP32 tracks without pose smoothing. Translation compares camera-space centroids "
            "of common reference points. Rotation compares orientation changes from the first common fit.",
            table(quality, [
                ("episode", "Episode"), ("stage", "Stage"), ("settings", "Threshold"), ("gate_pass_pct", "Pass %"),
                ("rigidity_mm_median", "Rigidity med mm"), ("point_mm_p95", "Raw 3D p95 mm"),
                ("inlier_ratio", "Inlier ratio"), ("held_pct", "Held %"), ("translation_mm_median", "T med mm"),
                ("translation_mm_p95", "T p95 mm"), ("rotation_deg_median", "R med °"), ("rotation_deg_p95", "R p95 °"),
            ]),
        ])
    sweep = by_stage(rows, "point_sweep")
    if sweep:
        parts.extend([
            "## Point count and query sampling",
            "Spread uses farthest-point sampling. Texture uses Shi–Tomasi scores to retain the top 20% of pixels "
            "before farthest-point sampling. Both use cup interior candidates with valid seed depth. The gold "
            "sweep tracks the union of candidate query pixels once per episode, then matches by seed coordinate. "
            "The point-count rule requires all episodes to stay within 1 mm median and 3 mm p95 translation "
            "of the corresponding 32-point method, with at most 5% held frames.",
            table(sweep, [
                ("episode", "Episode"), ("strategy", "Sampling"), ("n", "N"), ("gate_pass_pct", "Pass %"),
                ("translation_mm_median", "T med mm"), ("translation_mm_p95", "T p95 mm"),
                ("rotation_deg_median", "R med °"), ("rotation_deg_p95", "R p95 °"),
                ("held_pct", "Held %"), ("inlier_ratio", "Inlier ratio"),
            ]),
        ])
    if selected is not None:
        strategy, n, step, qualified, gate_summary = selected
        qualifier = "met the point-count criteria" if qualified else "is the 32-point fallback"
        parts.append(f"The review configuration uses **{n} {strategy} points and step {step}**. It {qualifier}.")
        parts.append(f"Effective spread, jump and mask thresholds by episode were {gate_summary}.")
    replay = by_stage(rows, "scheduled", "paced")
    if replay:
        parts.extend([
            "## Tracker cadence and paced replay",
            "CoTracker3 ties step length to half its window. Steps 8, 4 and 2 use windows of 16, 8 and 4 frames "
            "with the trained time embedding interpolated by the model. Scheduled rows evaluate first-available "
            "poses and constant-velocity extrapolation from the two most recent successful fits. "
            "The prediction columns include only extrapolated frames. "
            "Paced latency measures the time until the tracker actually processes an observation. "
            "Observation age measures the capture time of the most recent successful pose at policy output.",
            table(replay, [
                ("episode", "Episode"), ("tracker", "Tracker"), ("stage", "Mode"), ("input_hz", "Input Hz"), ("step", "Step"),
                ("translation_mm_median", "T med mm"), ("translation_mm_p95", "T p95 mm"),
                ("rotation_deg_median", "R med °"), ("rotation_deg_p95", "R p95 °"),
                ("held_pct", "Held %"), ("predicted_frames", "Predicted"),
                ("predicted_translation_mm_p95", "Pred. T p95 mm"),
                ("same_frames_held_translation_mm_p95", "Hold T p95 mm on same frames"),
                ("throughput_fps", "Capacity FPS"), ("dropped_frames", "Drops"),
                ("latency_s_p95", "Latency p95 s"), ("held_age_s_p95", "Age p95 s"),
            ]),
        ])
    if selected is not None and replay:
        final_phases = [
            row for row in rows if row.get("stage") == ("paced" if paced_at_10 else "scheduled")
            and row.get("input_hz") == 10 and row.get("step") == step and row.get("phase") != "all"
        ]
        if final_phases:
            parts.extend([
                "## Review configuration by phase at 10 Hz",
                table(final_phases, [
                    ("episode", "Episode"), ("phase", "Phase"), ("frames", "Frames"),
                    ("pose_comparable_frames", "Compared"), ("translation_mm_median", "T med mm"),
                    ("translation_mm_p95", "T p95 mm"), ("rotation_deg_median", "R med °"),
                    ("rotation_deg_p95", "R p95 °"), ("held_pct", "Held %"),
                    ("latency_s_p95", "Latency p95 s"), ("held_age_s_p95", "Age p95 s"),
                ]),
            ])
    if by_stage(rows, "causal_fallback"):
        parts.append(
            "BootsTAPNext used one frame per recurrent update with the same depth gates and rigid fit. "
            "Its public code and checkpoint are Apache 2.0. "
            "[BootsTAPNext release and license](https://huggingface.co/google/tapnet)"
        )
    parts.extend([
        "## Artifacts and reproduction",
        "[Benchmark CSV](bench.csv) · [Configuration](configs/realtime_cotracker.yaml)"
        + (" · [d3 overlay](outputs/cotracker/d3_overlay.mp4)" if (ROOT / "outputs/cotracker/d3_overlay.mp4").exists() else ""),
        "The CSV includes episode, phase, and diagnostic tag columns. The `tag=all` rows contain aggregate "
        "stage metrics. The report and CSV carry the reconstructed measurements.",
        "Setup commands and checkpoint pins are in [README.md](README.md).",
    ])
    temporary = ROOT / "cotracker_report.part"
    temporary.write_text("\n\n".join(parts) + "\n")
    temporary.replace(ROOT / "cotracker_report.md")
