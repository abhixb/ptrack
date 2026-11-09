"""Query-point (sparse) TrackEverything run: object points sampled from the keyframe masks are tracked directly.

Query points are never merged by voxel de-duplication, so this isolates the grasp-merge failure of dense mode.
Sparse mode has no static/dynamic head output; `dyn` is derived from displacement instead.
Writes outputs/<ep>/top_query/tracks.npz in the same layout as track.py.
"""
import argparse
import json
import time

import numpy as np
import torch

from common import CACHE, CROP, OUT
from tecompat import TrackEverything


def sample_queries(seg, per_obj: int, stride: int = 1, seed: int = 0):
    rng = np.random.default_rng(seed)
    q, obj = [], []
    for k, t in list(enumerate(seg["keyframes"]))[::stride]:
        for o in range(seg["masks"].shape[1]):
            if seg["scores"][k, o] == 0:
                continue
            ys, xs = np.nonzero(seg["masks"][k, o])
            pick = rng.choice(len(ys), min(per_obj, len(ys)), replace=False)
            q.append(np.stack([np.full(len(pick), t), xs[pick], ys[pick]], 1))
            obj.append(np.full(len(pick), o))
    return np.concatenate(q).astype(np.float32), np.concatenate(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", required=True)
    ap.add_argument("--per_obj", type=int, default=40)
    ap.add_argument("--kf_stride", type=int, default=1, help="seed from every n-th mask keyframe")
    ap.add_argument("--dyn_thresh", type=float, default=0.03, help="scene units of displacement to call a point dynamic")
    args = ap.parse_args()

    cache = CACHE / str(args.ep)
    top = np.load(cache / "top.npy")
    geo = np.load(cache / "geometry_top.npz")
    seg = np.load(cache / "masks.npz")
    T = len(top)
    queries, obj = sample_queries(seg, args.per_obj, args.kf_stride)

    ext = geo["w2c"] if "w2c" in geo.files else np.repeat(np.eye(4, dtype=np.float32)[None], T, 0)
    model = TrackEverything.from_pretrained("katefgroup/TrackEverything", device="cuda", geometry_backend="pi3")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = time.time()
    out = model.infer(video=top, depths=geo["depth"], intrinsics=np.repeat(geo["K"][None], T, 0),
                      extrinsics=ext,
                      conf_mask=geo["conf_mask"].astype(np.float32), query_points_2d=queries, mode="sparse")
    torch.cuda.synchronize()
    elapsed = time.time() - tic
    peak = torch.cuda.max_memory_allocated() / 2**30

    xyz = out.query_coords[0].cpu().numpy()  # [T, N, 3]
    vis_raw = out.query_visibs[0].cpu().numpy()
    vis_prob = vis_raw if vis_raw.min() >= 0 and vis_raw.max() <= 1 else 1 / (1 + np.exp(-np.clip(vis_raw, -50, 50)))
    born = np.arange(T)[:, None] >= queries[None, :, 0]
    vis = (vis_prob > 0.5) & born

    src = queries[:, 0].astype(int)
    start = xyz[src, np.arange(len(src))]
    disp = np.where(born[..., None], xyz - start[None], 0)
    dyn = np.linalg.norm(disp, axis=-1).max(0) > args.dyn_thresh

    Hi, Wi = out.rgb.shape[-2:]
    K = out.intrinsics[0].cpu().numpy().copy()
    H, W = top.shape[1:3]
    K[0] *= (W - 1) / (Wi - 1)
    K[1] *= (H - 1) / (Hi - 1)

    out_dir = OUT / str(args.ep) / "top_query"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "tracks.npz", xyz=xyz.astype(np.float32), vis=vis, dyn=dyn, object_id=obj.astype(np.int8),
        src_time=src, geometry_source=np.array("pi3_fixedcam_top"), crop=np.array(CROP), K=K,
        w2c=out.extrinsics.squeeze(0).cpu().numpy().astype(np.float32),
        norm_factor=float(out.norm_factor), voxel=0.02, frame_range=np.array([0, T]), query=True,
    )
    diag = {"episode": args.ep, "tag": "top_query", "frames": T, "frame_range": [0, T], "voxel": 0.02, "geometry": "top",
            "tracker_seconds": elapsed, "tracker_fps": T / elapsed, "peak_vram_gb": peak,
            "tokens_total": int(len(queries)), "tokens_kept": int(len(queries)),
            "kept_per_object": np.bincount(obj, minlength=2).tolist(), "norm_factor": float(out.norm_factor)}
    (cache / "track_top_query.json").write_text(json.dumps(diag, indent=2))
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
