"""Pose comparison and RGB-depth measurement for the cup benchmark."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation


def comparison(estimate, reference, fixed_model, axis=None):
    """Move the same centered model with both pose estimates, keeping camera-space translation bias."""
    n = len(reference.held)
    rms, tilt, spin = (np.full(n, np.nan) for _ in range(3))
    both = np.isfinite(estimate.xyz).all(axis=-1) & np.isfinite(reference.xyz).all(axis=-1)
    anchors = np.flatnonzero(~estimate.held & ~reference.held & (both.sum(axis=1) >= 3))
    if not len(anchors):
        return rms, tilt, spin
    anchor = anchors[0]
    shared = both[anchor]
    est_center = estimate.xyz[:, shared].mean(axis=1)
    ref_center = reference.xyz[:, shared].mean(axis=1)
    valid = ~reference.held & np.isfinite(est_center).all(axis=-1)
    est_rotation = estimate.rotation[valid] @ estimate.rotation[anchor].T
    ref_rotation = reference.rotation[valid] @ reference.rotation[anchor].T
    model = fixed_model - fixed_model.mean(axis=0)
    moved_est = model @ est_rotation.transpose(0, 2, 1) + est_center[valid, None]
    moved_ref = model @ ref_rotation.transpose(0, 2, 1) + ref_center[valid, None]
    rms[valid] = np.sqrt(np.mean(np.sum((moved_est - moved_ref) ** 2, axis=-1), axis=-1)) * 1000
    if axis is not None:
        relative = Rotation.from_matrix(ref_rotation.transpose(0, 2, 1) @ est_rotation)
        mapped = relative.apply(axis)
        tilt[valid] = np.degrees(np.arccos(np.clip(mapped @ axis, -1, 1)))
        quat = relative.as_quat()
        magnitude = np.hypot(quat[:, :3] @ axis, quat[:, 3])
        angles = 2 * np.arctan2(np.abs(quat[:, :3] @ axis), np.abs(quat[:, 3]))
        spin[valid] = np.where(magnitude > 1e-7, np.degrees(angles), np.nan)
    return rms, tilt, spin


def symmetry_axis(shape):
    """Fit a circular-cylinder axis to the initialized 3D points."""
    from scipy.optimize import least_squares

    points = shape[np.isfinite(shape).all(axis=1)]
    points = points - points.mean(axis=0)
    _, _, basis = np.linalg.svd(points, full_matrices=False)

    def radii(parameters):
        center, vector = parameters[:3], parameters[3:6]
        direction = vector / np.linalg.norm(vector)
        relative = points - center
        perpendicular = relative - (relative @ direction)[:, None] * direction
        return np.linalg.norm(perpendicular, axis=1) - parameters[6]

    candidates = [
        least_squares(radii, np.r_[np.zeros(3), vector, 0.04],
                      bounds=(np.r_[[-0.1] * 3, [-2] * 3, 0.015],
                              np.r_[[0.1] * 3, [2] * 3, 0.08]),
                      loss="soft_l1", f_scale=0.004, max_nfev=160)
        for vector in basis
    ]
    fitted = min(candidates, key=lambda item: item.cost)
    direction = fitted.x[3:6]
    direction = direction / np.linalg.norm(direction)
    if direction[1] > 0:
        direction = -direction
    return direction, float(np.median(np.abs(fitted.fun)) * 1000), fitted.x[6] * 1000


def jitter(poses, keep):
    valid = keep & ~poses.held & np.isfinite(poses.translation).all(axis=-1)
    if valid.sum() < 2:
        return np.array([]), np.array([])
    positions = poses.translation[valid]
    rotations = Rotation.from_matrix(poses.rotation[valid])
    translation = np.linalg.norm(positions - positions.mean(axis=0), axis=1) * 1000
    angles = np.degrees((rotations.mean().inv() * rotations).magnitude())
    return translation, angles


def registration(rgb, depth, box, limit=6):
    """Estimate a local integer depth-to-RGB shift using nearest rim edges."""
    x0, y0, x1, y1 = box
    roi = np.s_[y0 - limit:y1 + limit, x0 - limit:x1 + limit]
    gray = cv2.cvtColor(rgb[roi], cv2.COLOR_RGB2GRAY)
    edges_rgb = cv2.Canny(gray, 45, 115) > 0
    z = depth[roi]
    good = np.isfinite(z) & (z > 0)
    # A 5 mm level preserves near-field discontinuities without amplifying 1 mm quantization.
    scaled = np.uint8(np.clip((z - 0.35) * 200, 0, 255))
    edges_depth = (cv2.Canny(scaled, 8, 20) > 0) & (
        cv2.erode(good.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    )
    yy, xx = np.indices(gray.shape)
    cx, cy = (gray.shape[1] - 1) / 2, (gray.shape[0] - 1) / 2
    radial = np.sqrt(((xx - cx) / ((x1 - x0) / 2)) ** 2 + ((yy - cy) / ((y1 - y0) / 2)) ** 2)
    rim = (radial >= 0.65) & (radial <= 1.18)
    edges_rgb &= rim
    yd, xd = np.nonzero(edges_depth & rim & (xx >= limit) & (yy >= limit)
                         & (xx < gray.shape[1] - limit) & (yy < gray.shape[0] - limit))
    if len(xd) < 10 or edges_rgb.sum() < 10:
        return None
    distances = distance_transform_edt(~edges_rgb)
    shifts = [(dx, dy) for dy in range(-limit, limit + 1) for dx in range(-limit, limit + 1)]
    scores = np.array([np.minimum(distances[yd + dy, xd + dx], 8).mean() for dx, dy in shifts])
    initial = distances[yd, xd]
    best = shifts[int(np.argmin(scores))]
    return {
        "edge_count": len(xd), "mean_px": float(initial.mean()), "p95_px": float(np.quantile(initial, .95)),
        "dx": best[0], "dy": best[1], "improvement_px": float(scores[shifts.index((0, 0))] - scores.min()),
        "scores": scores, "shifts": shifts,
    }
