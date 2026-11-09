"""Collect per-clip diagnostics into markdown tables (outputs/tables.md), pasted into tracking_report.md."""
import json

import numpy as np
import pandas as pd

from common import CACHE, OUT, md_table


def load(path):
    return json.loads(path.read_text()) if path.exists() else {}


def fmt_mm(scene, mm):
    if scene is None or not np.isfinite(scene):
        return "n/a"
    return f"{scene:.4f} ({mm:.1f} mm)" if mm is not None else f"{scene:.4f}"


def row(ep, tag, geom_tag, role):
    out_dir = OUT / str(ep) if tag == "top_v0.02" else OUT / str(ep) / tag
    m = load(out_dir / "metrics.json")
    tr = load(CACHE / str(ep) / f"track_{tag}.json")
    g = load(CACHE / str(ep) / f"geometry_{geom_tag}.json")
    if not m:
        return None
    return {
        "episode": ep, "role": role, "frames": f"{tr['frames']} ({tr['frame_range'][0]}-{tr['frame_range'][1]})",
        "geometry": f"pi3 {geom_tag}", "voxel": tr["voxel"],
        "tracker FPS": f"{tr['tracker_fps']:.1f}", "tracker VRAM GB": f"{tr['peak_vram_gb']:.1f}",
        "Pi3 VRAM GB": f"{g.get('pi3_peak_vram_gb', float('nan')):.1f}",
        "pts duster/box": f"{m['duster_points']}/{m['box_points']}",
        "dyn % duster/box": f"{m['duster_dynamic_pct']:.0f}/{m['box_dynamic_pct']:.0f}",
        "box jitter": fmt_mm(m.get("box_jitter"), m.get("box_jitter_mm")),
        "duster jitter pre-grasp": fmt_mm(m.get("duster_jitter_pregrasp"), m.get("duster_jitter_pregrasp_mm")),
        "lost % duster/box": f"{m['duster_lost_pct']:.0f}/{m['box_lost_pct']:.0f}",
    }


def sanity_row(ep, tag, role):
    out_dir = OUT / str(ep) if tag == "top_v0.02" else OUT / str(ep) / tag
    m = load(out_dir / "metrics.json")
    if not m:
        return None
    on = m.get("duster_on_object_after_grasp", [])
    return {
        "episode": ep, "role": role, "tag": tag,
        "rise (mm)": f"{m.get('duster_rise_mm', float('nan')):.0f}",
        "travel (mm)": f"{m.get('duster_travel_mm', float('nan')):.0f}",
        "ends in box": m.get("duster_end_in_box"),
        "end-to-box centre (mm)": f"{m.get('duster_end_to_box_centre_mm', float('nan')):.0f}",
        "on-object after grasp (min/final)": f"{min(v for _, v in on):.2f}/{on[-1][1]:.2f}" if on else "n/a",
        "scale fit RMS (mm)": f"{m.get('scale_fit_rms_mm', float('nan')):.0f}",
        "scene units per m": f"{m.get('scale_scene_per_m', float('nan')):.3f}",
    }


def main():
    clips = pd.read_csv(OUT / "clips.csv")
    runs = [(int(r.episode_index), "top_v0.02", "top", r.role) for r in clips.itertuples()]
    extra = []
    for d in sorted(OUT.glob("*/*/tracks.npz")):
        ep, tag = int(d.parent.parent.name), d.parent.name
        role = clips.set_index("episode_index").loc[ep, "role"]
        extra.append((ep, tag, tag.split("_v")[0], role))
    rows = [r for r in (row(*x) for x in runs + extra) if r]
    sanity = [r for r in (sanity_row(ep, tag, role) for ep, tag, _, role in runs + extra) if r]

    geo = []
    for ep in clips.episode_index:
        for v in ("top", "joint"):
            g = load(CACHE / str(ep) / f"geometry_{v}.json")
            if g:
                geo.append({"episode": ep, "variant": v, "frames": g["frames"], "chunk/overlap": f"{g['chunk']}/{g['overlap']}",
                            "Pi3 fps": f"{g['pi3_fps']:.1f}", "peak VRAM GB": f"{g['pi3_peak_vram_gb']:.1f}",
                            "table flatness RMS (rel)": f"{g['table_flatness_rms_rel']:.4f}",
                            "table depth std raw (rel, median/p90)": f"{g['flicker_raw']['median_std'] / g['ref_median_depth']:.4f}/{g['flicker_raw']['p90_std'] / g['ref_median_depth']:.4f}",
                            "after per-frame align": f"{g['flicker_aligned']['median_std'] / g['ref_median_depth']:.4f}/{g['flicker_aligned']['p90_std'] / g['ref_median_depth']:.4f}",
                            "raw cam motion (rel, max chunk)": f"{max(g['raw_cam_motion_rel']):.4f}"})
    seg = []
    for ep in clips.episode_index:
        s = load(CACHE / str(ep) / "masks.json")
        if s:
            seg.append({"episode": ep, "keyframes": s["keyframes"], "detected duster/box": "/".join(f"{x:.2f}" for x in s["detected_frac"]),
                        "mask px f0 duster/box": "/".join(map(str, s["mask_px_frame0"])), "VRAM GB": f"{s['peak_vram_gb']:.1f}"})

    text = "\n\n".join([
        "## Per-clip tracking\n\n" + md_table(pd.DataFrame(rows)),
        "## Duster trajectory sanity\n\n" + md_table(pd.DataFrame(sanity)),
        "## Geometry\n\n" + md_table(pd.DataFrame(geo)),
        "## Segmentation\n\n" + md_table(pd.DataFrame(seg)),
    ])
    (OUT / "tables.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
