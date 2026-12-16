"""Write the round-3 acceptance, decisions, and open work summary."""
import argparse
import json
from pathlib import Path

from bench_round3 import POSE_COLUMNS, ROOT, load_config, save_md, table


def read(directory, phase):
    path = directory / f"{phase}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "configs/round3.yaml")
    args = parser.parse_args()
    config, base, source = load_config(args.config)
    dest = ROOT / config["results"]
    stage0 = read(dest, "phase0_measurement")
    stage1 = read(dest, "phase1_lifting")
    stage2 = read(dest, "phase2_rotation")
    stage3 = read(dest, "phase3_timing_4090")
    stage4 = read(dest, "phase4_robotracker")
    stage5 = read(dest, "phase5_sim3d")
    stage6 = read(dest, "phase6_episodes")
    stage7 = read(dest, "phase7_sweep")
    candidate_name = "CoTracker3 with in-mask depth median"
    ransac = stage2.get("provenance", {}).get("config", {}).get("run", {}).get("selected", 10)
    rotation_rows = [row for row in stage2.get("rows", [])
                     if row["setting"] == f"{ransac:g} mm" and row["split"] == "all" and row["hz"] == 10]
    baseline = [row for row in stage0.get("rows", []) if row.get("hz") == 10 and row.get("split") == "all"]
    compare = [{**row, "setting": candidate_name} for row in rotation_rows]
    quality_pass = len(compare) == len(source["episodes"]) and all(
        row.get("center_mm_median", float("inf")) <= 5 and row.get("center_mm_p95", float("inf")) <= 15
        and row.get("rotation_deg_median", float("inf")) <= 5 and row.get("rotation_deg_p95", float("inf")) <= 15
        and row["held_pct"] <= 5 for row in compare
    )
    timed = stage3.get("rows", [])
    chosen_timing = [r for r in timed if r["hz"] == 10]
    timing_ok = len(chosen_timing) == len(source["episodes"]) and all(r["passed"] for r in chosen_timing)
    sweep_complete = bool(stage7.get("rows"))
    sweep_selected = stage7.get("provenance", {}).get("config", {}).get("run", {}).get("accepted", False)
    final_status = "GO" if quality_pass and timing_ok and sweep_complete and sweep_selected else "NO-GO"
    reasons = []
    if not quality_pass:
        reasons.append("The tested configurations miss the original pose limits.")
    if not timing_ok:
        reasons.append("The required RTX 4090 timing gate remains open.")
    if not sweep_complete:
        reasons.append("The final product sweep remains gated on the preceding phases.")
    timing_text = (
        table(timed, (("episode", "Episode"), ("hz", "Input Hz"), ("sustained_fps", "Sustained Hz"),
                      ("drops", "Drops"), ("latency_s_median", "Latency p50 s"),
                      ("latency_s_p95", "Latency p95 s"), ("latency_s_max", "Latency max s"),
                      ("age_s_median", "Age p50 s"), ("age_s_p95", "Age p95 s"), ("age_s_max", "Age max s"),
                      ("headroom_mib", "Headroom MiB"), ("passed", "Timing passed")))
        if timed else "CUDA exposed an RTX 4070. Sustained rate, dropped frames, latency, observation age and headroom on the RTX 4090 remain unmeasured."
    )
    status = []
    for number, path, complete in (
        (0, "phase0_measurement", bool(stage0)),
        (1, "phase1_lifting", bool(stage1)),
        (2, "phase2_rotation", bool(stage2)),
        (3, "phase3_timing_4090", bool(timed)),
        (4, "phase4_robotracker", bool(stage4)),
        (5, "phase5_sim3d", bool(stage5)),
        (6, "phase6_episodes", bool(stage6)),
        (7, "phase7_sweep", bool(stage7.get("rows"))),
    ):
        if (dest / f"{path}.md").exists():
            status.append(f"- [Phase {number}]({path}.md)" + (
                " · See coverage and access limits." if number in (3, 4, 5, 6, 7) else " · Measured."
            ))
        elif not complete:
            status.append(f"- Phase {number} · Pending.")
    save_md(config, "phase7_sweep", "Phase 7 · Point count × step sweep", [
        "**Pending.** The plan places this sweep after Phases 1–6. The RTX 4090 timing gate and the remaining RoboTrack-Bench coverage prevent a final sweep decision.",
        "The intended matrix is 8, 12, 16 and 32 spread points crossed with steps 2 and 4. Each candidate will be scored against one fixed reference fit per episode, with the same fixed-model geometry used across the comparison.",
    ]) if not stage7.get("rows") else None
    description = (
        "**" + final_status + " for robot use.** " + " ".join(reasons)
    )
    comparison_scope = []
    if stage4:
        scored = [r for r in stage4["rows"] if r.get("tracker") == "robotracker"]
        comparison_scope.append(f"RoboTrack-Bench scored {len(scored)} public clips with RoboTracker. "
                                "The published complete comparison uses 307 clips.")
    if stage5:
        groups = [r for r in stage5["rows"] if r.get("split") == "all" and
                  r.get("setting") == "tracker_2d_noisy_depth"]
        counts = {mode: sum("center_mm_p95" in r for r in groups if r["initialization"] == mode)
                  for mode in ("pipeline", "known_shape")}
        comparison_scope.append(f"On noisy simulated depth with tracker queries, "
                                f"{counts['pipeline']} clips produced a pose with the regular initializer, and "
                                f"{counts['known_shape']} did with an oracle shape. The simulation covers "
                                f"{len(groups) // 2} clips and uses sparse rendered-depth estimates.")
    if stage6:
        count = len({r["episode"] for r in stage6["rows"] if r.get("split") == "all" and "episode" in r})
        comparison_scope.append(f"The expanded replay has measured {count} recordings. "
                                "Its report includes episode-level bootstrap intervals.")
    save_md(config, "round3_summary", "Round 3 · Point-track pose benchmark", [
        description,
        "The plan is worth using. RGB-reviewed static windows exposed estimator noise independently of the inter-tracker error. In d3’s last static interval, rotation jitter p95 was 27.94° for the baseline fit and 2.55° for TrackEverything. The same clips ruled out a transferable single-pixel registration shift under the tested rim model.",
        "## Review configuration",
        f"Use 32 spread queries, CoTracker3 step 2 and a four-frame runtime window, the in-mask 5×5 median and a {ransac:g} mm RANSAC threshold for further evaluation. The fitted shape and filter retain the round-2 settings. The 16-frame value is the trained positional embedding length. Baseline configuration is in [baseline_r2.yaml](../configs/baseline_r2.yaml).",
        table(baseline + compare, POSE_COLUMNS),
        "The original acceptance limits remain 5/15 mm median/p95 translation, 5/15° median/p95 rotation, and at most 5% held fits per episode. The fixed-model displacement column adds a comparison that includes motion of common geometry under the two rotations.",
        "## RTX 4090 timing",
        timing_text,
        "## Decisions needed",
        "- Keep full rotation for acceptance. The best d3 split was 21.01° tilt p95 and 23.72° spin p95. On d2 the corresponding values were 21.86° and 21.24°. Tilt p95 independently exceeds 15° on both.",
        "- Decide whether the policy requires absolute cup orientation. A calibrated object-pose reference would test it independently of TrackEverything. Compare against recorded camera3 target captures if available.",
        "- Secure RTX 4090 access for the paced gate and Ego-Exo4D access for the complete official 307-clip benchmark.",
        "## Phase results",
        "\n".join(status),
        " ".join(comparison_scope),
        "## Remaining questions",
        "- How much of the final-pose discrepancy comes from cup symmetry and how much is track or calibration bias?",
        "- How stable are the lifting changes on new cup placements and grasps, especially when the gripper occludes d2?",
        "- Can the selected configuration meet latency with live SAM 2.1 in the loop?",
    ])


if __name__ == "__main__":
    main()
