"""Quality checks and visualizations for one tracked clip.

Writes into the tracks.npz directory: overlay.mp4, tracks_3d.html, centroid.png, metrics.json.
"""
import argparse
import json
import subprocess

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from common import CACHE, DATA_EE, OUT, close_events, load_ee_episode  # noqa: E402

DUSTER, BOX = 0, 1
OBJ_NAMES = ("duster", "box")
OBJ_BGR = ((255, 160, 0), (0, 60, 255))
TRAIL_CMAPS = (cv2.COLORMAP_WINTER, cv2.COLORMAP_AUTUMN)
TRAIL = 12


def project(xyz: np.ndarray, K: np.ndarray) -> np.ndarray:
    z = np.clip(xyz[..., 2:3], 1e-6, None)
    return np.concatenate([xyz[..., :1] / z * K[0, 0] + K[0, 2], xyz[..., 1:2] / z * K[1, 1] + K[1, 2]], -1)


def track_std(xyz: np.ndarray, vis: np.ndarray, frames: slice) -> np.ndarray:
    """Per-track positional std (norm over axes) across visible frames in `frames`; nan if < 5 frames."""
    x = np.where(vis[frames, :, None], xyz[frames], np.nan)
    n = vis[frames].sum(0)
    with np.errstate(invalid="ignore"):
        s = np.sqrt(np.nansum(np.nanvar(x, axis=0), axis=-1))
    s[n < 5] = np.nan
    return s


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Sim(3) with dst ~ s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / a.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def fit_base_to_camera(tcp: np.ndarray, quat: np.ndarray, target: np.ndarray, iters: int = 50):
    """Fit target ~ s R (tcp + R_ee o) + t, alternating Umeyama and a linear solve for the grasp offset o.

    o is the held object's centroid in the TCP frame; initialized at the card's 13.5 cm along each TCP axis
    and the lowest-residual solution is kept.
    """
    R_ee = Rotation.from_quat(quat).as_matrix()
    best = None
    for axis in range(3):
        for sign in (1, -1):
            o = np.zeros(3)
            o[axis] = 0.135 * sign
            for _ in range(iters):
                src = tcp + np.einsum("tij,j->ti", R_ee, o)
                s, R, t = umeyama(src, target)
                rhs = (np.einsum("ij,tj->ti", R.T, target - t) / s - tcp).reshape(-1)
                o = np.linalg.lstsq(R_ee.reshape(-1, 3), rhs, rcond=None)[0]
            src = tcp + np.einsum("tij,j->ti", R_ee, o)
            resid = np.linalg.norm(s * src @ R.T + t - target, axis=1)
            rms_m = float(np.sqrt(np.mean(resid ** 2)) / s)
            if best is None or rms_m < best["rms_m"]:
                best = dict(s=float(s), R=R, t=t, o=o, rms_m=rms_m)
    return best


def table_frame(geom_npz, norm_factor):
    n = geom_npz["plane_normal"].astype(np.float64)
    c = geom_npz["plane_centroid"].astype(np.float64) / norm_factor
    if (-c) @ n < 0:
        n = -n
    e1 = np.cross(n, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return c, np.stack([e1, e2, n])  # rows: in-plane u, in-plane v, height


def to_table(xyz, c, B):
    return (xyz - c) @ B.T


def write_video(frames, path, fps=25):
    H, W = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    proc.wait()


def render_overlay(top, xyz, vis, obj, K, f0, gripper, ee_uv, path, max_per_obj=250, seed=0, scale=2):
    rng = np.random.default_rng(seed)
    show = np.concatenate([rng.permutation(np.flatnonzero(obj == o))[:max_per_obj] for o in (DUSTER, BOX)])
    uv = project(xyz[:, show], K) * scale
    ob = obj[show]
    lut = [cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cm)[:, 0] for cm in TRAIL_CMAPS]
    frames = []
    for t in range(len(xyz)):
        img = cv2.cvtColor(top[f0 + t], cv2.COLOR_RGB2BGR)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for dt in range(TRAIL, 0, -1):
            a, b = t - dt, t - dt + 1
            if a < 0:
                continue
            ok = vis[a, show] & vis[b, show]
            shade = int(255 * (1 - dt / TRAIL))
            for i in np.flatnonzero(ok):
                cv2.line(img, tuple(np.int32(uv[a, i])), tuple(np.int32(uv[b, i])),
                         tuple(int(c) for c in lut[ob[i]][shade]), scale, cv2.LINE_AA)
        for i in np.flatnonzero(vis[t, show]):
            cv2.circle(img, tuple(np.int32(uv[t, i])), 2 * scale, OBJ_BGR[ob[i]], -1, cv2.LINE_AA)
        if ee_uv is not None:
            p = tuple(np.int32(ee_uv[f0 + t] * scale))
            cv2.drawMarker(img, p, (255, 255, 255), cv2.MARKER_TILTED_CROSS, 14 * scale, 2 * scale)
        g = "closed" if gripper[f0 + t] > 0.5 else "open"
        cv2.putText(img, f"f{f0 + t}  gripper {g}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        for k, (name, col) in enumerate((("duster", OBJ_BGR[DUSTER]), ("box", OBJ_BGR[BOX]),
                                         ("EE (FK)", (255, 255, 255)))):
            y = img.shape[0] - 20 - 32 * k
            cv2.circle(img, (24, y - 8), 9, col, -1)
            cv2.putText(img, name, (42, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        frames.append(img)
    write_video(frames, path)


def write_plotly(xyz, vis, obj, frames: dict, path):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    names = list(frames)
    fig = make_subplots(rows=1, cols=len(names), specs=[[{"type": "scene"}] * len(names)],
                        subplot_titles=[f"{n} (f{frames[n]})" for n in names])
    colors = ("#1f77ff", "#e8402a")
    for c, n in enumerate(names):
        t = frames[n]
        for o in (DUSTER, BOX):
            for visible in (True, False):
                m = (obj == o) & (vis[t] == visible)
                p = xyz[t, m]
                fig.add_trace(go.Scatter3d(
                    x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers",
                    marker=dict(size=2 if visible else 1.5, color=colors[o], opacity=0.9 if visible else 0.25),
                    name=f"{OBJ_NAMES[o]}{'' if visible else ' (occluded)'}", legendgroup=f"{o}{visible}",
                    showlegend=c == 0), row=1, col=c + 1)
    lo, hi = np.nanpercentile(xyz[:, obj >= 0].reshape(-1, 3), [1, 99], axis=0)
    pad = 0.1 * (hi - lo).max()
    for c in range(len(names)):
        key = "scene" if c == 0 else f"scene{c + 1}"
        fig.layout[key].update(
            xaxis=dict(range=[lo[0] - pad, hi[0] + pad]), yaxis=dict(range=[hi[1] + pad, lo[1] - pad]),
            zaxis=dict(range=[hi[2] + pad, lo[2] - pad]), aspectmode="cube",
            camera=dict(eye=dict(x=0, y=-0.3, z=-2.0), up=dict(x=0, y=-1, z=0)))
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=40, b=0),
                      title="Object tracks in camera frame (scene units, z = depth)")
    fig.write_html(path, include_plotlyjs=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, required=True)
    ap.add_argument("--tag", default="top_v0.02")
    args = ap.parse_args()

    out_dir = OUT / str(args.ep) if args.tag == "top_v0.02" else OUT / str(args.ep) / args.tag
    tr = np.load(out_dir / "tracks.npz")
    cache = CACHE / str(args.ep)
    geom_name = str(tr["geometry_source"]).split("_")[-1]
    geom = np.load(cache / f"geometry_{geom_name}.npz")
    seg = np.load(cache / "masks.npz")
    top = np.load(cache / "top.npy", mmap_mode="r")
    action = np.load(cache / "action.npy")
    clip = pd.read_csv(OUT / "clips.csv").set_index("episode_index").loc[args.ep]

    xyz, vis, obj, dyn, K = tr["xyz"], tr["vis"], tr["object_id"], tr["dyn"], tr["K"]
    f0, f1 = tr["frame_range"]
    T = f1 - f0
    closes, opens = close_events(action[:, 6])
    grasp, release = int(clip.grasp_frame), int(clip.release_frame)
    c, B = table_frame(geom, float(tr["norm_factor"]))
    born = np.arange(T)[:, None] >= (tr["src_time"][None])

    m = {"episode": args.ep, "tag": args.tag, "frames": int(T), "frame_range": [int(f0), int(f1)],
         "grasp_frame": grasp, "release_frame": release, "close_frames": closes.tolist(), "open_frames": opens.tolist()}
    for o in (DUSTER, BOX):
        sel = obj == o
        m[f"{OBJ_NAMES[o]}_points"] = int(sel.sum())
        m[f"{OBJ_NAMES[o]}_dynamic_pct"] = float(100 * dyn[sel].mean()) if sel.any() else float("nan")
        vis_frac = (vis[:, sel] & born[:, sel]).sum(0) / np.maximum(born[:, sel].sum(0), 1)
        m[f"{OBJ_NAMES[o]}_lost_pct"] = float(100 * (vis_frac < 0.5).mean()) if sel.any() else float("nan")

    pre = slice(0, max(min(grasp - f0, T) - 10, 0))  # stop 10 frames before closing, the gripper is already on it
    m["box_jitter"] = float(np.nanmedian(track_std(xyz[:, obj == BOX], vis[:, obj == BOX], slice(0, T))))
    m["duster_jitter_pregrasp"] = float(np.nanmedian(track_std(xyz[:, obj == DUSTER], vis[:, obj == DUSTER], pre))) \
        if pre.stop > 5 else float("nan")

    # duster centroid: median over all duster tracks (tracker keeps predicting through occlusion)
    duster = obj == DUSTER
    cen = np.nanmedian(np.where(born[:, duster, None], xyz[:, duster], np.nan), axis=1)
    cen_tab = to_table(cen, c, B)
    box_tab = to_table(np.nanmedian(np.where(born[:, obj == BOX, None], xyz[:, obj == BOX], np.nan), axis=1), c, B)
    # footprint from frame 0, before the arm can drag box tracks around
    box_pts_start = to_table(xyz[0, (obj == BOX) & vis[0]], c, B)
    g_rel, r_rel = grasp - f0, release - f0
    if 0 <= g_rel < T and 0 <= r_rel < T:
        h0 = np.nanmedian(cen_tab[max(g_rel - 30, 0):max(g_rel - 10, 1), 2])
        m["duster_rise"] = float(np.nanmax(cen_tab[g_rel:r_rel, 2]) - h0)
        lo, hi = np.percentile(box_pts_start[:, :2], [5, 95], axis=0) if len(box_pts_start) else (np.nan, np.nan)
        end_uv = np.nanmedian(cen_tab[-10:, :2], axis=0)
        m["duster_end_in_box"] = bool(np.all(end_uv >= lo) and np.all(end_uv <= hi))
        m["duster_end_to_box_centre"] = float(np.linalg.norm(end_uv - np.median(box_pts_start[:, :2], axis=0)))
        m["duster_travel"] = float(np.linalg.norm(cen_tab[-1, :2] - cen_tab[max(g_rel - 10, 0), :2]))

    # on-object check at keyframes after grasp: share of visible duster tracks projecting inside the dilated mask
    kernel = np.ones((11, 11), np.uint8)
    on_obj = []
    for k, t in enumerate(seg["keyframes"]):
        t_rel = t - f0
        if not (0 <= t_rel < T) or seg["scores"][k, DUSTER] == 0 or t < grasp:
            continue
        v = vis[t_rel] & duster
        if v.sum() < 5:
            continue
        mask = cv2.dilate(seg["masks"][k, DUSTER].astype(np.uint8), kernel) > 0
        uv = np.round(project(xyz[t_rel, v], K)).astype(int)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < mask.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < mask.shape[0])
        hit = np.zeros(len(uv), bool)
        hit[inside] = mask[uv[inside, 1], uv[inside, 0]]
        on_obj.append((int(t), float(hit.mean())))
    m["duster_on_object_after_grasp"] = on_obj
    m["duster_on_object_final"] = on_obj[-1][1] if on_obj else float("nan")

    # metric scale and camera<-base from the carry segment
    ee_uv = None
    ee = load_ee_episode(clip.ee_id)
    t_ee = ee["t"] - ee["t"][0]
    t25 = np.arange(len(action)) / 25
    tcp = np.stack([np.interp(t25, t_ee, ee["pos"][:, k]) for k in range(3)], -1)
    quat = Rotation.from_quat(ee["quat"])
    quat25 = (quat[np.clip(np.searchsorted(t_ee, t25), 0, len(t_ee) - 1)]).as_quat()
    carry = np.arange(grasp + 8, release - 3)
    carry = carry[(carry >= f0) & (carry < f1) & np.isfinite(cen[np.clip(carry - f0, 0, T - 1)]).all(1)]
    if len(carry) >= 10:
        fit = fit_base_to_camera(tcp[carry], quat25[carry], cen[carry - f0])
        m["scale_scene_per_m"] = fit["s"]
        m["scale_fit_rms_mm"] = 1000 * fit["rms_m"]
        m["grasp_offset_tcp_m"] = fit["o"].tolist()
        m["cam_R_base"] = fit["R"].tolist()
        m["cam_t_base"] = fit["t"].tolist()
        s = fit["s"]
        for k in ("box_jitter", "duster_jitter_pregrasp", "duster_rise", "duster_end_to_box_centre", "duster_travel"):
            if k in m and np.isfinite(m[k]):
                m[k + "_mm"] = 1000 * m[k] / s
        tip = tcp + np.einsum("tij,j->ti", Rotation.from_quat(quat25).as_matrix(), fit["o"])
        ee_uv = project(s * tip @ fit["R"].T + fit["t"], K)

    render_overlay(top, xyz, vis, obj, K, f0, action[:, 6], ee_uv, out_dir / "overlay.mp4")
    key_frames = {"start": 0}
    if 0 <= g_rel < T:
        key_frames["grasp"] = g_rel
    if 0 <= r_rel < T:
        key_frames["release"] = r_rel
    write_plotly(xyz, vis, obj, key_frames, out_dir / "tracks_3d.html")

    fig, ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    t_axis = np.arange(f0, f1)
    s = m.get("scale_scene_per_m")
    scale = 100 / s if s else 1.0
    unit = "cm" if s else "scene units"
    for i, lab in enumerate(("table u", "table v", "height above table")):
        ax[i].plot(t_axis, cen_tab[:, i] * scale, color="#1f77ff", label="duster centroid")
        ax[i].plot(t_axis, box_tab[:, i] * scale, color="#e8402a", alpha=0.6, label="box centroid")
        for f in closes:
            ax[i].axvline(f, color="k", ls="--", lw=0.8)
        for f in opens:
            ax[i].axvline(f, color="gray", ls=":", lw=0.8)
        ax[i].set_ylabel(f"{lab}\n[{unit}]")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[-1].set_xlabel("frame (dashed = gripper close, dotted = open)")
    fig.suptitle(f"episode {args.ep} ({args.tag})")
    fig.tight_layout()
    fig.savefig(out_dir / "centroid.png", dpi=110)

    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps({k: v for k, v in m.items() if k not in ("cam_R_base", "duster_on_object_after_grasp")}, indent=2))


if __name__ == "__main__":
    main()
