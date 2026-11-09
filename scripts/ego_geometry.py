"""Prepare one HumanEgo (Project Aria) recording for the tracker.

Frames, intrinsics and head poses come from the dataset; object masks are its per-frame masks sampled every 16
frames. Depth comes from Pi3 in overlapping chunks, scaled to metres by comparing Pi3 camera motion with the
SLAM trajectory. The fixed-camera alignment of geometry.py does not apply, so each frame keeps its own depth.

Writes cache/<ep>/{top.npy, arm.npy, obj.npy, geometry_top.npz, geometry_top.json, masks.npz}.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from common import CACHE, ROOT
from geometry import run_pi3, stitch_chunks
from tecompat import Pi3LongAnnotator

CONF_PERCENTILE = 20
PAIR_STEP = 10


def load_recording(root: Path):
    frames, c2w, arm, obj = [], [], [], []
    # the first frames are the walk to the table and have no masks
    for d in sorted(p for p in root.iterdir() if (p / "mask_arm.png").exists()):
        frames.append(cv2.cvtColor(cv2.imread(str(d / "rgb.png")), cv2.COLOR_BGR2RGB))
        cam = json.loads((d / "aria_cam_rgb.json").read_text())
        c2w.append(cam["c2w"])
        arm.append(cv2.imread(str(d / "mask_arm.png"), cv2.IMREAD_GRAYSCALE) > 127)
        obj.append([cv2.imread(str(d / f"mask_obj{o}.png"), cv2.IMREAD_GRAYSCALE) > 127 for o in (1, 2)])
    return np.stack(frames), np.array(c2w, np.float64), np.array(cam["k"], np.float32), np.stack(arm), np.stack(obj)


def metric_scale(chunks, centres, chunk_scales, c2w):
    """Metres per Pi3 unit: pairwise camera distances are rotation-free, so no trajectory alignment is needed."""
    pi3, slam, per_chunk = 0.0, 0.0, []
    for (s, e), c, scale in zip(chunks, centres, chunk_scales):
        a = np.linalg.norm(c[PAIR_STEP:] - c[:-PAIR_STEP], axis=1).sum() * scale
        b = np.linalg.norm(c2w[s + PAIR_STEP:e, :3, 3] - c2w[s:e - PAIR_STEP, :3, 3], axis=1).sum()
        pi3, slam = pi3 + a, slam + b
        per_chunk.append(b / max(a, 1e-9))
    return slam / pi3, per_chunk


def reprojection_error(depth, K, w2c, static, gap=8, step=16):
    """Median |predicted - observed| depth in metres when static pixels of frame t are warped into frame t + gap."""
    h, w = depth.shape[1:]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    errs = []
    for t in range(0, len(depth) - gap, step):
        m = static[t]
        d = depth[t][m]
        cam = np.stack([(xs[m] - cx) / fx * d, (ys[m] - cy) / fy * d, d, np.ones_like(d)])
        rel = w2c[t + gap] @ np.linalg.inv(w2c[t])
        p = rel @ cam
        u = np.round(p[0] / p[2] * fx + cx).astype(int)
        v = np.round(p[1] / p[2] * fy + cy).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (p[2] > 0)
        ok[ok] = static[t + gap][v[ok], u[ok]]
        errs.append(np.abs(depth[t + gap][v[ok], u[ok]] - p[2][ok]))
    errs = np.concatenate(errs)
    return float(np.median(errs)), float(np.percentile(errs, 90))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True, help="e.g. serve_bread/aria/mps_serve_bread_040_vrs")
    ap.add_argument("--ep", required=True)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--overlap", type=int, default=8)
    ap.add_argument("--every", type=int, default=16)
    args = ap.parse_args()

    frames, c2w, K, arm, obj = load_recording(ROOT / "data/humanego" / args.clip / "preprocess/all_data")
    cache = CACHE / args.ep
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "top.npy", frames)
    np.save(cache / "arm.npy", arm)
    np.save(cache / "obj.npy", obj)
    keyframes = np.arange(0, len(frames), args.every)
    kf_masks = obj[keyframes]
    np.savez_compressed(cache / "masks.npz", keyframes=keyframes, masks=kf_masks,
                        scores=kf_masks.any((2, 3)).astype(np.float32))

    annot = Pi3LongAnnotator(checkpoint_path="yyfz233/Pi3", chunk_size=args.chunk, overlap=args.overlap, viz_dir=None)
    annot.to("cuda")
    annot._load_model()
    torch.cuda.reset_peak_memory_stats()
    tic = time.time()
    chunks, depth, conf, _, _, centres, _ = run_pi3(annot, frames, None, args.chunk, args.overlap)
    torch.cuda.synchronize()
    elapsed = time.time() - tic
    peak = torch.cuda.max_memory_allocated() / 2**30
    del annot
    torch.cuda.empty_cache()

    thresh = float(np.percentile(np.concatenate([c.ravel() for c in conf]), CONF_PERCENTILE))
    raw, conf_low, chunk_scales = stitch_chunks(chunks, depth, conf, args.overlap, thresh)
    scale, per_chunk = metric_scale(chunks, centres, chunk_scales, c2w)

    H, W = frames.shape[1:3]
    up = lambda d: np.stack([cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR) for x in d])
    metric = up(raw) * scale
    valid = up((conf_low > thresh).astype(np.float32)) > 0.5
    w2c = np.linalg.inv(c2w)
    moving = arm | obj.any(1)
    static = valid & ~np.stack([cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0 for m in moving])
    reproj_med, reproj_p90 = reprojection_error(metric, K, w2c, static)

    centres_m = c2w[:, :3, 3]
    diag = {
        "episode": args.ep, "clip": args.clip, "frames": len(frames), "pi3_seconds": elapsed,
        "pi3_fps": len(frames) / elapsed, "pi3_peak_vram_gb": peak, "metres_per_pi3_unit": scale,
        "per_chunk_scale_p10_p90": np.percentile(per_chunk, [10, 90]).tolist(),
        "head_path_m": float(np.linalg.norm(np.diff(centres_m, axis=0), axis=1).sum()),
        "median_depth_m": float(np.median(metric[static])),
        "reprojection_depth_err_m": {"median": reproj_med, "p90": reproj_p90},
    }
    np.savez_compressed(cache / "geometry_top.npz", depth=metric.astype(np.float32), conf_mask=valid,
                        K=K, w2c=w2c.astype(np.float32), crop=np.array((0, 0, W, H)))
    (cache / "geometry_top.json").write_text(json.dumps(diag, indent=2))
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
