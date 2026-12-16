"""Per-episode and per-phase metrics and review artifacts for camera3."""
import shutil
import subprocess

import cv2
import numpy as np

from cup_metrics import edge_alignment, pose_errors, raw_rigidity, summarize


def add_rows(rows, label, count, strategy, step, phase, lifted, uv, gold, gold_vis, camera, poses=None,
             gold_poses=None, settings="", **extra):
    valid = np.isfinite(lifted.depth_m)
    comparable = valid & gold_vis & np.isfinite(gold).all(axis=-1) & (gold[..., 2] > 0)
    gold_uv = camera.project(gold)
    pixel_delta = np.linalg.norm(uv - gold_uv, axis=-1)
    depth_delta = (lifted.depth_m - gold[..., 2]) * 1000
    point_delta = np.linalg.norm(lifted.xyz - gold, axis=-1) * 1000
    # Hold gold depth fixed to express the image-plane contribution in millimeters.
    planar = np.linalg.norm(camera.lift(uv, gold[..., 2], undistort=True)[..., :2] - gold[..., :2], axis=-1) * 1000
    rigidity, rigidity_frame = raw_rigidity(lifted.xyz, lifted.visible)
    if poses is not None:
        translation, rotation = pose_errors(poses, gold_poses)
    for segment in ("all", "static", "moving", "unknown"):
        frames = np.ones(len(phase), bool) if segment == "all" else phase == segment
        if not frames.any():
            continue
        row = {
            **extra, "stage": label, "n": count, "strategy": strategy, "step": step,
            "phase": segment, "settings": settings, "frames": int(frames.sum()),
            "gate_pass_pct": float(valid[frames].mean() * 100),
            "invalid_point_frames": int((~valid[frames]).sum()),
            "center_missing_point_frames": int(lifted.center_missing[frames].sum()),
            "median_replaced_point_frames": int(lifted.replaced[frames].sum()),
            "rigidity_reference_frame": rigidity_frame,
            "rigidity_frames": int(np.isfinite(rigidity[frames]).sum()),
            **summarize(rigidity[frames], "rigidity_mm"),
        }
        if poses is not None:
            row.update(
                held_pct=float(poses.held[frames].mean() * 100),
                inlier_ratio=float(poses.inlier_ratio[frames].mean()),
                pose_comparable_frames=int(np.isfinite(translation[frames]).sum()),
                **summarize(translation[frames], "translation_mm"),
                **summarize(rotation[frames], "rotation_deg"),
            )
        for tag, tags in {
            "all": np.ones_like(valid),
            "visibility": {"visible": lifted.visible, "invisible": ~lifted.visible},
            "boundary": {
                "interior_ge6px": lifted.boundary_px >= 6,
                "interior_lt6px": (lifted.boundary_px >= 0) & (lifted.boundary_px < 6),
                "outside": lifted.boundary_px < 0,
                "mask_unknown": ~np.isfinite(lifted.boundary_px),
            },
            "spread": {
                "spread_le15mm": lifted.spread_mm <= 15,
                "spread_gt15mm": lifted.spread_mm > 15,
                "spread_unknown": ~np.isfinite(lifted.spread_mm),
            },
            "read": {"replaced": lifted.replaced, "not_replaced": ~lifted.replaced},
        }.items():
            for tag_value, keeps in ({"all": tags} if tag == "all" else tags).items():
                keep = comparable & frames[:, None] & keeps
                # Keep empty tag rows so a removed stratum remains visible after gating.
                rows.append({
                    **row, "tag": tag, "tag_value": tag_value,
                    "comparable_point_frames": int(keep.sum()),
                    **summarize(pixel_delta[keep], "error_2d_px"),
                    **summarize(planar[keep], "lateral_mm"),
                    **summarize(depth_delta[keep], "signed_depth_mm"),
                    **summarize(np.abs(depth_delta[keep]), "abs_depth_mm"),
                    **summarize(point_delta[keep], "point_mm"),
                })
    return point_delta, comparable


def dot(image, point, color, radius=3, marker=None):
    if not np.isfinite(point).all():
        return
    u, v = np.rint(point).astype(int)
    h, w = image.shape[:2]
    if 0 <= u < w and 0 <= v < h:
        if marker is None:
            cv2.circle(image, (u, v), radius, color, -1, cv2.LINE_AA)
        else:
            cv2.drawMarker(image, (u, v), color, marker, radius * 3, 1, cv2.LINE_AA)


def caption(image, text, y=19):
    cv2.putText(image, text, (7, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (7, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)


def alignment_artifacts(directory, episode):
    directory.mkdir(parents=True, exist_ok=True)
    offsets = []
    for frame in np.linspace(0, len(episode.rgb) - 1, 3).astype(int):
        offset, rgb_edges, depth_edges = edge_alignment(episode.rgb[frame], episode.depth[frame])
        image = cv2.cvtColor(episode.rgb[frame], cv2.COLOR_RGB2BGR)
        image[rgb_edges] = (255, 170, 0)
        image[depth_edges] = (0, 100, 255)
        image[rgb_edges & depth_edges] = (0, 255, 0)
        caption(image, f"RGB cyan | depth orange | nearest RGB edge mean {offset:.2f} px")
        cv2.imwrite(str(directory / f"frame_{frame:04d}.jpg"), image)
        offsets.append((int(frame), offset))
    return offsets


def worst_crops(directory, episode, uv, gold, lifted, point_error, comparable):
    directory.mkdir(parents=True, exist_ok=True)
    gold_uv = episode.project(gold)
    specimens = []
    worst = np.flatnonzero(comparable)
    worst = worst[np.argsort(-point_error.ravel()[worst], kind="stable")[:20]]
    for rank, index in enumerate(worst, 1):
        t, p = np.unravel_index(index, point_error.shape)
        points = np.stack((uv[t, p], gold_uv[t, p]))
        h, w = episode.rgb.shape[1:3]
        lo = np.floor(np.min(points, axis=0) - 38).astype(int).clip(0, [w - 1, h - 1])
        hi = np.ceil(np.max(points, axis=0) + 39).astype(int).clip(lo + 1, [w, h])
        crop = cv2.cvtColor(episode.rgb[t, lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_RGB2BGR)
        dot(crop, points[0] - lo, (0, 100, 255), marker=cv2.MARKER_CROSS)
        dot(crop, points[1] - lo, (0, 255, 0), marker=cv2.MARKER_TILTED_CROSS)
        if crop.shape[1] < 425:
            crop = cv2.resize(crop, (425, round(crop.shape[0] * 425 / crop.shape[1])), interpolation=cv2.INTER_NEAREST)
        crop = cv2.copyMakeBorder(crop, 43, 0, 0, 0, cv2.BORDER_CONSTANT)
        caption(crop, f"#{rank} frame {t} point {p} | 3D error {point_error[t, p]:.0f} mm", 17)
        caption(crop, f"Co orange {lifted.depth_m[t, p] * 1000:.0f} mm | gold green {gold[t, p, 2] * 1000:.0f} mm", 36)
        cv2.imwrite(str(directory / f"{rank:02d}_frame{t:04d}_point{p:02d}.jpg"), crop)
        specimens.append({
            "rank": rank, "frame_index": int(t), "point_index": int(p), "point_mm": point_error[t, p],
            "co_depth_mm": lifted.depth_m[t, p] * 1000, "gold_depth_mm": gold[t, p, 2] * 1000,
        })
    return specimens


def overlay(path, episode, uv, lifted, fitted, gold):
    path.parent.mkdir(parents=True, exist_ok=True)
    fps = 1 / np.median(np.diff(episode.times))
    height, width = episode.rgb.shape[1:3]
    temporary = path.with_name(path.stem + ".render.mp4")
    video = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not video.isOpened():
        raise IOError(f"Could not open overlay writer {path}")
    fit_uv = episode.project(fitted.xyz)
    gold_uv = episode.project(gold.xyz)
    try:
        for t, rgb in enumerate(episode.rgb):
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for p, raw in enumerate(uv[t]):
                passed = np.isfinite(lifted.depth_m[t, p])
                dot(image, raw, (180, 180, 180) if passed else (15, 15, 240), 4)
                dot(image, gold_uv[t, p], (0, 215, 0), 4, cv2.MARKER_TILTED_CROSS)
                dot(image, fit_uv[t, p], (0, 144, 255), 4, cv2.MARKER_CROSS)
            caption(image, f"{t:04d} | gold fit green | raw gray | rigid fit orange | rejected red")
            if fitted.held[t]:
                caption(image, "CoTracker pose held or unavailable", 39)
            if gold.held[t]:
                caption(image, "TrackEverything pose held or unavailable", 59)
            video.write(image)
    finally:
        video.release()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        temporary.replace(path)
        return
    encoded = path.with_name(path.stem + ".h264.mp4")
    subprocess.run(
        [ffmpeg, "-loglevel", "error", "-y", "-i", str(temporary), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(encoded)],
        check=True,
    )
    encoded.replace(path)
    temporary.unlink()
