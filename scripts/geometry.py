"""Per-frame depth for the fixed top camera with Pi3 (VGGT-Omega weights are gated).

Pi3 runs in overlapping chunks (bf16). Instead of stitching per-frame poses, the camera is forced to be fixed:
extrinsics are identity, intrinsics are the median over frames, and only per-frame depth varies. Chunk depths
are brought to a common scale on their overlap, then each frame gets a robust affine (scale, shift) fit against
the temporal-median depth on static pixels, which removes monocular flicker without touching moving objects.

Variants:
  top    Pi3 on cropped top frames only.
  joint  Pi3 on top + wrist frames of the same timesteps; only the top outputs are kept.

Writes cache/<ep>/geometry_<variant>.npz with depth [T,H,W] (crop resolution), K [3,3], conf [T,H,W],
raw_depth [T,h,w] (model resolution, chunk-aligned only) and diagnostics.
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch

from common import CACHE, CROP
from tecompat import Pi3LongAnnotator, recover_intrinsic_from_rays_d

CONF_PERCENTILE = 20  # Pi3 confidence is poorly calibrated here (median ~0.03), so threshold relatively


def center_crop_to_aspect(frames: np.ndarray, aspect_hw: float) -> np.ndarray:
    h, w = frames.shape[1:3]
    new_h = int(round(w * aspect_hw))
    top = (h - new_h) // 2
    return frames[:, top:top + new_h]


def chunk_ranges(T: int, size: int, overlap: int) -> list[tuple[int, int]]:
    step = size - overlap
    ranges = [(s, min(s + size, T)) for s in range(0, max(T - overlap, 1), step)]
    if len(ranges) >= 2 and ranges[-1][1] - ranges[-1][0] <= overlap:
        ranges[-2] = (ranges[-2][0], ranges[-1][1])
        ranges.pop()
    return ranges


def run_pi3(annot, top: np.ndarray, wrist: np.ndarray | None, size: int, overlap: int):
    T, H, W = top.shape[:3]
    th, tw = annot._compute_target_size(H, W)
    top_t = annot._preprocess_rgbs(top, th, tw)
    wrist_t = annot._preprocess_rgbs(center_crop_to_aspect(wrist, H / W), th, tw) if wrist is not None else None

    chunks, depth, conf, K, cam_motion, all_centres = [], [], [], [], [], []
    for s, e in chunk_ranges(T, size, overlap):
        imgs = top_t[:, s:e]
        if wrist_t is not None:
            imgs = torch.cat([imgs, wrist_t[:, s:e]], dim=1)
        out = annot._run_model_chunk(imgs.contiguous())
        n = e - s
        local = out["local_points"][:n].float()
        depth.append(local[..., 2].numpy())
        conf.append(out["conf"][:n].numpy())
        K.append(recover_intrinsic_from_rays_d(local, ndc_coords=False, force_center_principal_point=False).numpy())
        poses = out["camera_poses"][:n].numpy()
        all_centres.append(poses[:, :3, 3])
        centres = poses[:, :3, 3] / np.median(depth[-1])
        cam_motion.append(float(np.linalg.norm(centres - centres.mean(0), axis=1).max()))
        chunks.append((s, e))
        torch.cuda.empty_cache()
    return chunks, depth, conf, K, cam_motion, all_centres, (th, tw)


def stitch_chunks(chunks, depth, conf, overlap, thresh):
    """Scale each chunk to chunk 0 via the median depth ratio on confident overlap pixels."""
    T = chunks[-1][1]
    h, w = depth[0].shape[1:]
    out_d = np.zeros((T, h, w), np.float32)
    out_c = np.zeros((T, h, w), np.float32)
    scales = [1.0]
    for i, (s, e) in enumerate(chunks):
        if i > 0:
            prev_s = chunks[i - 1][0]
            a = depth[i - 1][s - prev_s:] * scales[-1]
            b = depth[i][: a.shape[0]]
            m = (conf[i - 1][s - prev_s:] > thresh) & (conf[i][: a.shape[0]] > thresh)
            scales.append(float(np.median(a[m] / b[m])))
        # later chunks overwrite the overlap, except the first frames which overlap the previous chunk tail
        keep = slice(overlap // 2 if i > 0 else 0, None)
        out_d[s:e][keep] = depth[i][keep] * scales[-1]
        out_c[s:e][keep] = conf[i][keep]
    return out_d, out_c, scales


def robust_affine(x: np.ndarray, y: np.ndarray, iters: int = 5) -> tuple[float, float]:
    """Fit y ~ a*x + b, dropping residuals beyond 3 robust sigmas each iteration."""
    keep = np.ones_like(x, dtype=bool)
    a, b = 1.0, 0.0
    for _ in range(iters):
        A = np.stack([x[keep], np.ones(keep.sum())], 1)
        a, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        r = y - (a * x + b)
        sigma = 1.4826 * np.median(np.abs(r[keep])) + 1e-9
        keep = np.abs(r) < 3 * sigma
    return float(a), float(b)


def align_frames(depth: np.ndarray, valid: np.ndarray, rounds: int = 2):
    ref = np.median(depth, axis=0)
    params = np.zeros((len(depth), 2), np.float32)
    for _ in range(rounds):
        out = np.empty_like(depth)
        for t in range(len(depth)):
            near_ref = np.abs(depth[t] - ref) < 0.1 * ref
            m = valid[t] & near_ref
            a, b = robust_affine(depth[t][m], ref[m])
            out[t] = a * depth[t] + b
            params[t] = (a, b)
        depth_aligned = out
        ref = np.median(depth_aligned, axis=0)
    return depth_aligned, ref, params


def unproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (xs - K[0, 2]) / K[0, 0] * depth
    y = (ys - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], -1)


def fit_table_plane(points: np.ndarray, iters: int = 500, tol: float = 0.01, seed: int = 0):
    """RANSAC plane on the reference pointmap. tol is relative to the median depth."""
    rng = np.random.default_rng(seed)
    pts = points.reshape(-1, 3)
    tol = tol * np.median(pts[:, 2])
    best, best_n = None, 0
    for _ in range(iters):
        p = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((pts - p[0]) @ n) < tol
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    centroid = pts[best].mean(0)
    _, _, vt = np.linalg.svd(pts[best] - centroid, full_matrices=False)
    normal = vt[2]
    return normal, centroid, best.reshape(points.shape[:2])


def flicker_stats(depth: np.ndarray, table: np.ndarray, plane_depth: np.ndarray) -> dict:
    """Temporal depth std on table pixels, skipping frames where something sits above the table (the arm)."""
    occluded = depth < plane_depth[None] * 0.95
    d = np.where(occluded, np.nan, depth)[:, table]
    std = np.nanstd(d, axis=0)
    return {"median_std": float(np.nanmedian(std)), "p90_std": float(np.nanpercentile(std, 90)),
            "occluded_frac": float(occluded[:, table].mean())}


def plane_depth_map(normal, centroid, K, shape):
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    rays = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs)], -1)
    return (centroid @ normal) / (rays @ normal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, required=True)
    ap.add_argument("--variant", choices=["top", "joint"], default="top")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--overlap", type=int, default=8)
    args = ap.parse_args()

    cache = CACHE / str(args.ep)
    top = np.load(cache / "top.npy")
    wrist = np.load(cache / "wrist.npy") if args.variant == "joint" else None
    if args.variant == "joint":
        # top + wrist doubles the views per chunk; halve the timesteps to keep the token budget
        args.chunk, args.overlap = args.chunk // 2, args.overlap // 2

    annot = Pi3LongAnnotator(checkpoint_path="yyfz233/Pi3", chunk_size=args.chunk, overlap=args.overlap, viz_dir=None)
    annot.to("cuda")
    annot._load_model()
    torch.cuda.reset_peak_memory_stats()
    tic = time.time()
    chunks, depth, conf, Ks, cam_motion, _, (th, tw) = run_pi3(annot, top, wrist, args.chunk, args.overlap)
    torch.cuda.synchronize()
    elapsed = time.time() - tic
    peak = torch.cuda.max_memory_allocated() / 2**30
    del annot
    torch.cuda.empty_cache()

    thresh = float(np.percentile(np.concatenate([c.ravel() for c in conf]), CONF_PERCENTILE))
    raw, conf_low, chunk_scales = stitch_chunks(chunks, depth, conf, args.overlap, thresh)
    valid = conf_low > thresh
    aligned, ref, affine = align_frames(raw, valid)

    T, H, W = top.shape[:3]
    K_low = np.median(np.concatenate(Ks), axis=0)
    K = K_low.copy()
    K[0] *= W / tw
    K[1] *= H / th

    normal, centroid, table = fit_table_plane(unproject(ref, K_low))
    plane_d = plane_depth_map(normal, centroid, K_low, ref.shape)
    table &= valid.mean(0) > 0.5
    resid = np.abs((unproject(ref, K_low)[table] - centroid) @ normal)

    diag = {
        "episode": args.ep, "variant": args.variant, "frames": T, "chunk": args.chunk, "overlap": args.overlap,
        "model_res": [th, tw], "pi3_seconds": elapsed, "pi3_fps": T / elapsed, "pi3_peak_vram_gb": peak,
        "chunk_scales": chunk_scales, "raw_cam_motion_rel": cam_motion,
        "conf_thresh": thresh, "table_frac": float(table.mean()), "table_flatness_rms_rel": float(np.sqrt(np.mean(resid ** 2)) / np.median(ref)),
        "flicker_raw": flicker_stats(raw, table, plane_d), "flicker_aligned": flicker_stats(aligned, table, plane_d),
        "affine_scale_range": [float(affine[:, 0].min()), float(affine[:, 0].max())],
        "ref_median_depth": float(np.median(ref)),
    }

    up = lambda d: np.stack([cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR) for x in d])
    np.savez_compressed(
        cache / f"geometry_{args.variant}.npz",
        depth=up(aligned).astype(np.float32), conf=up(conf_low).astype(np.float16),
        conf_mask=up(valid.astype(np.float32)) > 0.5, K=K.astype(np.float32),
        raw_depth=raw.astype(np.float16), ref_depth=ref, table=table, plane_normal=normal, plane_centroid=centroid,
        K_low=K_low, affine=affine, crop=np.array(CROP),
    )
    (cache / f"geometry_{args.variant}.json").write_text(json.dumps(diag, indent=2))
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
