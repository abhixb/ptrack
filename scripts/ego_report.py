"""Overlays and accuracy metrics for HumanEgo tracks, measured against the dataset's per-frame object masks.

Tracks live in the first camera's frame in scene units; xyz * norm_factor is metres. Writes overlay.mp4,
tracks_3d.html and metrics.json next to tracks.npz.
"""
import argparse
import json

import cv2
import numpy as np
import plotly.graph_objects as go

from analyze import write_video
from common import CACHE, OUT

COLORS = ((60, 220, 60), (60, 60, 240))
TRAIL = 12
MAX_SHOW = 150
CONTACT_PX = 15


def project(xyz, w2c, K):
    """xyz [T, N, 3], w2c [T, 4, 4] -> uv [T, N, 2], z [T, N]."""
    cam = xyz @ np.transpose(w2c[:, :3, :3], (0, 2, 1)) + w2c[:, None, :3, 3]
    z = cam[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([cam[..., 0] / z * K[0, 0] + K[0, 2], cam[..., 1] / z * K[1, 1] + K[1, 2]], -1)
    return uv, z


def first_contact(arm, obj):
    """First frame where the arm mask comes within CONTACT_PX of the object; the body at frame 0 does not count."""
    kernel = np.ones((2 * CONTACT_PX + 1,) * 2, np.uint8)
    for t in range(len(arm)):
        if obj[t].any() and (cv2.dilate(obj[t].astype(np.uint8), kernel) > 0)[arm[t]].any():
            return t
    return len(arm)


def on_mask(uv, vis, z, masks):
    """Fraction of visible points on the object's mask at each frame, plus their pixel distance to it."""
    T, H, W = masks.shape
    hit, dist = np.full(T, np.nan), np.full(T, np.nan)
    px = np.round(np.nan_to_num(uv, nan=-1e6, posinf=-1e6, neginf=-1e6)).astype(np.int64)
    for t in range(T):
        m = vis[t] & (z[t] > 0) & (px[t, :, 0] >= 0) & (px[t, :, 0] < W) & (px[t, :, 1] >= 0) & (px[t, :, 1] < H)
        if not m.any() or not masks[t].any():
            continue
        dt = cv2.distanceTransform((~masks[t]).astype(np.uint8), cv2.DIST_L2, 5)
        d = dt[px[t, m, 1], px[t, m, 0]]
        hit[t], dist[t] = (d == 0).mean(), np.median(d)
    return hit, dist


def bins(x, n=4):
    return [None if np.isnan(p).all() else round(float(np.nanmean(p)), 3) for p in np.array_split(x, n)]


def render(frames, uv, vis, obj, names, path, fps=30):
    rng = np.random.default_rng(0)
    show = np.concatenate([rng.permutation(np.flatnonzero(obj == o))[:MAX_SHOW] for o in (0, 1)])
    uv, vis, ob = uv[:, show], vis[:, show], obj[show]
    out = []
    for t in range(len(frames)):
        img = cv2.resize(cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
        for i in range(len(show)):
            col = COLORS[ob[i]]
            for a in range(max(t - TRAIL, 0), t):
                if vis[a, i] and vis[a + 1, i]:
                    cv2.line(img, tuple(np.int32(uv[a, i] * 1.5)), tuple(np.int32(uv[a + 1, i] * 1.5)), col, 1, cv2.LINE_AA)
            if vis[t, i]:
                cv2.circle(img, tuple(np.int32(uv[t, i] * 1.5)), 3, col, -1, cv2.LINE_AA)
        cv2.putText(img, f"f{t}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        for k, name in enumerate(names):
            y = img.shape[0] - 20 - 30 * k
            cv2.circle(img, (24, y - 8), 9, COLORS[k], -1)
            cv2.putText(img, name, (42, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out.append(img)
    write_video(out, path, fps=fps)


def write_3d(xyz_m, vis, obj, names, path):
    fig = go.Figure()
    for k, t in enumerate(np.linspace(0, len(xyz_m) - 1, 3).astype(int)):
        for o, name in enumerate(names):
            p = xyz_m[t, (obj == o) & vis[t]]
            fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name=f"{name} f{t}",
                                       marker=dict(size=2, color=("#2ca02c", "#d62728")[o], opacity=0.35 + 0.3 * k)))
    fig.update_layout(scene=dict(aspectmode="data"), title="Object tracks in the first camera's frame (metres)")
    fig.write_html(path, include_plotlyjs=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--names", nargs=2, required=True)
    args = ap.parse_args()

    cache = CACHE / args.ep
    run = OUT / args.ep / args.tag
    tr = np.load(run / "tracks.npz")
    xyz, vis, obj, K, w2c = tr["xyz"], tr["vis"], tr["object_id"], tr["K"], tr["w2c"]
    norm = float(tr["norm_factor"])
    frames, arm, masks = np.load(cache / "top.npy"), np.load(cache / "arm.npy"), np.load(cache / "obj.npy")
    uv, z = project(xyz, w2c, K)

    metrics = {"episode": args.ep, "tag": args.tag or "dense", "points": np.bincount(obj, minlength=2).tolist(),
               "norm_factor_m": norm, "dyn_frac": float(tr["dyn"].mean())}
    for o, name in enumerate(args.names):
        sel = obj == o
        contact = first_contact(arm, masks[:, o])
        hit, dist = on_mask(uv[:, sel], vis[:, sel], z[:, sel], masks[:, o])
        pre = slice(0, contact)
        v = vis[pre][:, sel]
        p = np.where(v[..., None], xyz[pre][:, sel] * norm, np.nan)
        enough = v.sum(0) >= 8
        with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            std = np.linalg.norm(np.nanstd(p[:, enough], axis=0), axis=-1) if enough.any() else np.array([np.nan])
        src = tr["src_time"][sel]
        early = src < 16
        hit_early, _ = on_mask(uv[:, sel][:, early], vis[:, sel][:, early], z[:, sel][:, early], masks[:, o])
        metrics[name] = {
            "first_contact_frame": contact, "on_mask_by_quarter": bins(hit), "px_to_mask_by_quarter": bins(dist),
            "precontact_jitter_mm": round(float(np.nanmedian(std)) * 1000, 1),
            "first_16f_points_on_mask_by_quarter": bins(hit_early),
        }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics))
    render(frames, uv, vis, obj, args.names, run / "overlay.mp4")
    write_3d(xyz * norm, vis, obj, args.names, run / "tracks_3d.html")


if __name__ == "__main__":
    main()
