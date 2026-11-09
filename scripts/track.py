"""TrackEverything on the cropped top view with precomputed fixed-camera geometry, then object-only filtering.

Tracks are kept if (a) their birth cell lies inside an object mask at the latest keyframe <= birth frame, or
(b) the tracker's own cell->token map assigns a masked cell to them at any keyframe. Object id is the majority
vote over those hits.

Writes outputs/<ep>[/<tag>]/tracks.npz and cache/<ep>/track_<tag>.json (timing, VRAM, counts).
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch

from common import CACHE, CROP, OUT
from tecompat import TrackEverything

N_OBJ = 2


def downsample_masks(masks: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """[K, O, H, W] bool -> [K, O, h, w] bool; a cell counts if most of it is covered."""
    K, O = masks.shape[:2]
    out = np.zeros((K, O) + hw, bool)
    for k in range(K):
        for o in range(O):
            out[k, o] = cv2.resize(masks[k, o].astype(np.float32), hw[::-1], interpolation=cv2.INTER_AREA) > 0.5
    return out


def select_object_tokens(tokens, masks_small: np.ndarray, keyframes: np.ndarray):
    N = tokens.coords.shape[0]
    votes = np.zeros((N, N_OBJ), np.int64)
    src_t = tokens.src_time.numpy()
    src_y = tokens.src_y.numpy()
    src_x = tokens.src_x.numpy()

    kf_idx = np.searchsorted(keyframes, src_t, side="right") - 1
    ok = kf_idx >= 0
    for o in range(N_OBJ):
        hit = np.zeros(N, bool)
        hit[ok] = masks_small[kf_idx[ok], o, src_y[ok], src_x[ok]]
        votes[hit, o] += 1
    birth_hits = (votes > 0).any(1)

    c2t = tokens.cell_to_token.numpy()
    for k, t in enumerate(keyframes):
        for o in range(N_OBJ):
            ids = c2t[t][masks_small[k, o]]
            np.add.at(votes[:, o], ids, 1)
    keep = votes.sum(1) > 0
    return keep, votes.argmax(1), birth_hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", required=True)
    ap.add_argument("--geom", default="top")
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or f"{args.geom}_v{args.voxel:g}"

    cache = CACHE / str(args.ep)
    top = np.load(cache / "top.npy")
    geo = np.load(cache / f"geometry_{args.geom}.npz")
    seg = np.load(cache / "masks.npz")
    end = args.end or len(top)
    sl = slice(args.start, end)
    T = end - args.start

    video = top[sl]
    depth = geo["depth"][sl]
    conf = geo["conf_mask"][sl].astype(np.float32)
    K = np.repeat(geo["K"][None], T, 0)
    ext = geo["w2c"][sl] if "w2c" in geo.files else np.repeat(np.eye(4, dtype=np.float32)[None], T, 0)

    model = TrackEverything.from_pretrained("katefgroup/TrackEverything", device="cuda", geometry_backend="pi3")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = time.time()
    out = model.infer(video=video, depths=depth, intrinsics=K, extrinsics=ext, conf_mask=conf,
                      voxel_size=args.voxel, mode="dense")
    torch.cuda.synchronize()
    elapsed = time.time() - tic
    peak = torch.cuda.max_memory_allocated() / 2**30
    tokens = out.tracks()
    Hi, Wi = out.rgb.shape[-2:]
    Hf, Wf = tokens.cell_to_token.shape[1:]
    K_inf = out.intrinsics[0].cpu().numpy()
    norm_factor = float(out.norm_factor)
    w2c = out.extrinsics.squeeze(0).cpu().numpy()
    del out, model
    torch.cuda.empty_cache()

    in_seg = (seg["keyframes"] >= args.start) & (seg["keyframes"] < end)
    keyframes = seg["keyframes"][in_seg] - args.start
    masks_small = downsample_masks(seg["masks"][in_seg], (Hf, Wf))
    keep, obj, birth_hits = select_object_tokens(tokens, masks_small, keyframes)

    coords = tokens.coords[keep].numpy()
    vis_logit = tokens.visibs[keep].numpy()
    dyn_logit = tokens.dyn_logits[keep].numpy()
    written = vis_logit > -100
    dyn_prob = 1 / (1 + np.exp(-np.clip(dyn_logit, -50, 50)))
    dyn = ((dyn_prob > 0.5) & written).any(1)

    # inference-res intrinsics -> crop-res intrinsics, for projecting tracks onto the cropped frames
    H, W = top.shape[1:3]
    K_crop = K_inf.copy()
    K_crop[0] *= (W - 1) / (Wi - 1)
    K_crop[1] *= (H - 1) / (Hi - 1)

    out_dir = OUT / str(args.ep) if tag == "top_v0.02" else OUT / str(args.ep) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "tracks.npz",
        xyz=coords.transpose(1, 0, 2).astype(np.float32),
        vis=(vis_logit > 0).T,
        vis_logit=np.clip(vis_logit, -100, 100).T.astype(np.float16),
        dyn=dyn,
        dyn_prob=dyn_prob.T.astype(np.float16),
        object_id=obj[keep].astype(np.int8),
        src_time=tokens.src_time.numpy()[keep],
        birth_hit=birth_hits[keep],
        geometry_source=np.array(f"pi3_fixedcam_{args.geom}"),
        crop=np.array(CROP),
        K=K_crop,
        w2c=w2c.astype(np.float32),
        norm_factor=norm_factor,
        voxel=args.voxel,
        frame_range=np.array([args.start, end]),
    )
    diag = {
        "episode": args.ep, "tag": tag, "frames": T, "frame_range": [args.start, end], "voxel": args.voxel,
        "geometry": args.geom, "inference_res": [int(Hi), int(Wi)], "grid": [int(Hf), int(Wf)],
        "tracker_seconds": elapsed, "tracker_fps": T / elapsed, "peak_vram_gb": peak,
        "tokens_total": int(tokens.coords.shape[0]), "tokens_kept": int(keep.sum()),
        "kept_per_object": np.bincount(obj[keep], minlength=N_OBJ).tolist(),
        "kept_via_birth": int(birth_hits[keep].sum()), "norm_factor": norm_factor,
    }
    (cache / f"track_{tag}.json").write_text(json.dumps(diag, indent=2))
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
