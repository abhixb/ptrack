"""Depth lifting, raw diagnostics, and causal rigid-pose estimation."""
from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Gates:
    visibility: bool = False
    spread_mm: float = np.inf
    jump_mm: float = np.inf
    jump_window_s: float = 0.2
    mask_px: float = np.inf
    undistort: bool = False
    patch_in_mask: bool = False
    edge_gate_px: float = 0.0
    residual_mm: float = np.inf


class Lifted(NamedTuple):
    xyz: np.ndarray
    depth_m: np.ndarray
    visible: np.ndarray
    boundary_px: np.ndarray
    spread_mm: np.ndarray
    replaced: np.ndarray
    center_missing: np.ndarray


def sample_frame(episode, depth, mask, uv, vis, gates, time, previous_depth, previous_time, predicted_depth=None):
    n = len(uv)
    sampled = np.full(n, np.nan, dtype=np.float64)
    spread = np.full(n, np.nan, dtype=np.float64)
    boundary = np.full(n, np.nan, dtype=np.float64)
    replaced = np.zeros(n, dtype=bool)
    center_missing = np.ones(n, dtype=bool)
    height, width = depth.shape
    finite = np.isfinite(uv).all(axis=-1)
    x, y = np.rint(np.where(finite[:, None], uv, -1)).astype(int).T
    in_frame = finite & (x >= 0) & (y >= 0) & (x < width) & (y < height)
    if mask.any():
        # Pixel centers on either side of the boundary are half a pixel from it.
        inside = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
        outside = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        signed = np.where(mask, inside - 0.5, 0.5 - outside)
        boundary[in_frame] = signed[y[in_frame], x[in_frame]]
    read = in_frame & (vis if gates.visibility else True)
    robust = np.isfinite(gates.spread_mm)
    for i in np.flatnonzero(read):
        u, v = x[i], y[i]
        center = depth[v, u]
        center_missing[i] = not (np.isfinite(center) and center > 0)
        region = np.s_[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
        patch = depth[region]
        usable = np.isfinite(patch) & (patch > 0)
        if gates.patch_in_mask:
            usable &= mask[region]
        valid = patch[usable]
        if len(valid):
            spread[i] = np.ptp(valid) * 1000
        if robust:
            if len(valid) and spread[i] <= gates.spread_mm:
                sampled[i] = np.median(valid)
                replaced[i] = center_missing[i]
        elif not center_missing[i]:
            sampled[i] = center
        elif len(valid):
            sampled[i] = np.median(valid)
            replaced[i] = True
    if np.isfinite(gates.jump_mm):
        jump = (time - previous_time <= gates.jump_window_s) & (
            np.abs(sampled - previous_depth) * 1000 > gates.jump_mm
        )
        sampled[jump] = np.nan
    if np.isfinite(gates.mask_px):
        sampled[~(boundary >= -gates.mask_px)] = np.nan
    if gates.edge_gate_px > 0:
        sampled[~(boundary >= gates.edge_gate_px)] = np.nan
    if predicted_depth is not None:
        residual = np.abs(sampled - predicted_depth) * 1000
        sampled[residual > gates.residual_mm] = np.nan
    accepted = np.isfinite(sampled)
    previous_depth[accepted] = sampled[accepted]
    previous_time[accepted] = time
    return Lifted(
        episode.lift(uv, sampled, gates.undistort), sampled, vis, boundary, spread, replaced, center_missing,
    )


def lift_tracks(episode, masks, uv, visible, gates):
    last_depth = np.full(uv.shape[1], np.nan)
    last_time = np.full(uv.shape[1], -np.inf)
    rows = [
        sample_frame(episode, depth, mask, points, vis, gates, time, last_depth, last_time)
        for depth, mask, points, vis, time in zip(episode.depth, masks, uv, visible, episode.times, strict=True)
    ]
    return Lifted(*(np.stack(column) for column in zip(*rows)))


def raw_rigidity(xyz, visible):
    valid = visible & np.isfinite(xyz).all(axis=-1)
    output = np.full(len(xyz), np.nan)
    reference = np.flatnonzero(visible.all(axis=1))
    if not len(reference):
        return output, None
    left, right = np.triu_indices(xyz.shape[1], 1)
    distance = np.linalg.norm(xyz[:, left] - xyz[:, right], axis=-1)
    usable = valid[:, left] & valid[:, right] & np.isfinite(distance[reference[0]])
    for i, (dist, keep) in enumerate(zip(distance, usable)):
        if keep.any():
            output[i] = np.median(np.abs(dist[keep] - distance[reference[0], keep])) * 1000
    return output, int(reference[0])


def phases(gold_xyz, gold_vis):
    # Fixed-shape gold poses produce a centroid whose position is independent of visibility.
    gold = fit_sequence(gold_xyz, {"reference_fraction": 0.9, "iterations": 200, "inlier_mm": 10},
                        visible=gold_vis)
    centroid = gold.translation.copy()
    centroid[gold.held] = np.nan
    speed = np.linalg.norm(np.diff(centroid, axis=0, prepend=np.full((1, 3), np.nan)), axis=-1)
    moving = speed >= 0.003
    phase = np.where(np.isfinite(speed), "static", "unknown").astype("<U7")
    bounds = np.flatnonzero(np.diff(np.r_[False, moving, False]))
    for start, end in bounds.reshape(-1, 2):
        if end - start >= 5:
            phase[start:end] = "moving"
    if len(phase) > 1 and np.isfinite(centroid[0]).all():
        phase[0] = phase[1]
    return phase


def kabsch(source, target):
    a = source.mean(axis=-2)
    b = target.mean(axis=-2)
    covariance = np.swapaxes(source - a[..., None, :], -1, -2) @ (target - b[..., None, :])
    u, s, vt = np.linalg.svd(covariance)
    # The second singular direction distinguishes a 3-D pose from collinear points.
    ok = s[..., 1] > np.maximum(s[..., 0] * 1e-6, 1e-12)
    v = np.swapaxes(vt, -1, -2)
    ut = np.swapaxes(u, -1, -2)
    v[..., :, -1] *= np.linalg.det(v @ ut)[..., None]
    rotation = v @ ut
    translation = b - np.einsum("...ij,...j->...i", rotation, a)
    return rotation, translation, ok


def ransac(source, target, iterations, threshold_m, rng):
    n = len(source)
    if n < 3:
        return None
    triplets = rng.random((iterations, n)).argpartition(2, axis=1)[:, :3]
    rotations, translations, valid = kabsch(source[triplets], target[triplets])
    errors = np.linalg.norm(source @ np.swapaxes(rotations, -1, -2) + translations[:, None] - target, axis=-1)
    inliers = (errors <= threshold_m) & valid[:, None]
    counts = inliers.sum(axis=-1)
    best = np.lexsort((np.where(inliers, errors, 0).sum(axis=-1), -counts))[0]
    keep = inliers[best]
    if counts[best] < 3:
        return None
    rotation, translation, valid = kabsch(source[keep], target[keep])
    if not valid:
        return None
    keep = np.linalg.norm(source @ rotation.T + translation - target, axis=-1) <= threshold_m
    if keep.sum() < 3:
        return None
    rotation, translation, valid = kabsch(source[keep], target[keep])
    return (rotation, translation, keep) if valid else None


class PoseFilter:
    def __init__(self, options):
        self.options = options
        self.previous = None
        self.vel = np.zeros(3)
        self.omega = np.zeros(3)

    @staticmethod
    def alpha(hz, dt):
        r = 2 * np.pi * dt * hz
        return r / (1 + r)

    def apply(self, rotation, translation, time):
        raw_rotation = Rotation.from_matrix(rotation)
        out_rotation, out_translation = raw_rotation, translation
        if self.previous is not None:
            prior_raw_r, prior_raw_t, prior_r, prior_t, last_time = self.previous
            dt = time - last_time
            alpha = self.alpha(self.options["derivative_cutoff_hz"], dt)
            self.vel += alpha * ((translation - prior_raw_t) / dt - self.vel)
            self.omega += alpha * ((raw_rotation * prior_raw_r.inv()).as_rotvec() / dt - self.omega)
            base = self.options["min_cutoff_hz"]
            beta = self.options["beta"]
            out_translation = prior_t + self.alpha(base + beta * np.linalg.norm(self.vel), dt) * (translation - prior_t)
            delta = (raw_rotation * prior_r.inv()).as_rotvec()
            out_rotation = Rotation.from_rotvec(self.alpha(base + beta * np.linalg.norm(self.omega), dt) * delta) * prior_r
        self.previous = raw_rotation, translation, out_rotation, out_translation, time
        return out_rotation.as_matrix(), out_translation


class RigidFit:
    """Freeze a centered reference shape and process each observation exactly once."""
    def __init__(self, count, options, filtered=False, seed=0):
        self.options = options
        self.required = max(3, int(np.ceil(options["reference_fraction"] * count)))
        self.rng = np.random.default_rng(seed)
        self.filter = PoseFilter(options) if filtered else None
        self.reference = None
        self.center = None
        self.rotation = np.full((3, 3), np.nan)
        self.translation = np.full(3, np.nan)
        self.latest_time = np.nan

    def frame(self, points, time, visible):
        valid = np.isfinite(points).all(axis=-1) & visible
        if self.reference is None and valid.sum() >= self.required:
            self.center = points[valid].mean(axis=0)
            self.reference = np.where(valid[:, None], points - self.center, np.nan)
        held, ratio = True, 0.0
        if self.reference is not None:
            eligible = np.isfinite(self.reference).all(axis=-1)
            matched = valid & eligible
            fit = ransac(
                self.reference[matched], points[matched], self.options["iterations"],
                self.options["inlier_mm"] / 1000, self.rng,
            )
            if fit is not None:
                rotation, translation, inliers = fit
                self.rotation, self.translation = (
                    (rotation, translation) if self.filter is None else self.filter.apply(rotation, translation, time)
                )
                self.latest_time = time
                held, ratio = False, inliers.sum() / eligible.sum()
        fitted = np.full_like(points, np.nan)
        if self.reference is not None:
            fitted = self.reference @ self.rotation.T + self.translation
        return self.rotation, self.translation, held, ratio, fitted


class Poses(NamedTuple):
    rotation: np.ndarray
    translation: np.ndarray
    held: np.ndarray
    inlier_ratio: np.ndarray
    xyz: np.ndarray


def fit_sequence(xyz, options, times=None, visible=None, filtered=False, seed=0):
    fitter = RigidFit(xyz.shape[1], options, filtered=filtered, seed=seed)
    times = np.arange(len(xyz)) if times is None else times
    visible = np.ones(xyz.shape[:2], dtype=bool) if visible is None else visible
    rows = [fitter.frame(points, time, vis) for points, time, vis in zip(xyz, times, visible, strict=True)]
    return Poses(*(np.stack(column) for column in zip(*rows)))


def pose_errors(estimate, gold):
    # Use the same reference point IDs for the centroid of each pose.
    t = np.full(len(gold.held), np.nan)
    r = np.full_like(t, np.nan)
    anchors = np.flatnonzero(
        ~estimate.held & ~gold.held
        & (np.isfinite(estimate.xyz).all(axis=-1) & np.isfinite(gold.xyz).all(axis=-1)).any(axis=1)
    )
    if not len(anchors):
        return t, r
    anchor = anchors[0]
    shared = np.isfinite(estimate.xyz[anchor]).all(axis=-1) & np.isfinite(gold.xyz[anchor]).all(axis=-1)
    ec = estimate.xyz[:, shared].mean(axis=1)
    gc = gold.xyz[:, shared].mean(axis=1)
    valid = ~gold.held & np.isfinite(ec).all(axis=-1)
    # Absolute camera-space centroid discrepancy, plus relative orientation from the shared anchor.
    t[valid] = np.linalg.norm(ec[valid] - gc[valid], axis=-1) * 1000
    er = estimate.rotation[valid] @ estimate.rotation[anchor].T
    gr = gold.rotation[valid] @ gold.rotation[anchor].T
    r[valid] = np.degrees(Rotation.from_matrix(er @ np.swapaxes(gr, -1, -2)).magnitude())
    return t, r


def edge_alignment(rgb, depth):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rgb_edges = cv2.Canny(gray, 70, 150) > 0
    valid = np.isfinite(depth) & (depth > 0)
    # Quantize to 5 mm per level for Canny and suppress edges at invalid-depth holes.
    depth_gray = np.clip(np.where(valid, depth, 0) * 200, 0, 255).astype(np.uint8)
    depth_edges = cv2.Canny(depth_gray, 8, 20) > 0
    depth_edges &= cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if not rgb_edges.any() or not depth_edges.any():
        return np.nan, rgb_edges, depth_edges
    return float(distance_transform_edt(~rgb_edges)[depth_edges].mean()), rgb_edges, depth_edges


def summarize(values, prefix):
    data = np.asarray(values)
    data = data[np.isfinite(data)]
    if not len(data):
        return {}
    return {f"{prefix}_{key}": float(value) for key, value in zip(
        ("median", "p95", "max"), (*np.quantile(data, [0.5, 0.95]), data.max()), strict=True,
    )}
