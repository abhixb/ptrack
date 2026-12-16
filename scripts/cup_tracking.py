"""Camera3 inputs and model adapters for the cup benchmark."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Episode:
    rgb: np.ndarray
    depth: np.ndarray
    times: np.ndarray
    K: np.ndarray
    model: str
    coeffs: np.ndarray

    @property
    def distortion(self):
        if not self.coeffs.size or not np.any(self.coeffs):
            return None
        if self.model.lower().split(".")[-1] in ("brown_conrady", "modified_brown_conrady"):
            return self.coeffs
        raise ValueError(f"Unsupported nonzero camera3 distortion model {self.model}")

    def lift(self, uv, depth, undistort=False):
        rays = (uv - self.K[:2, 2]) / self.K.diagonal()[:2]
        if undistort and self.distortion is not None:
            valid = np.isfinite(uv).all(axis=-1)
            if valid.any():
                rays[valid] = cv2.undistortPoints(uv[valid].reshape(-1, 1, 2), self.K, self.distortion)[:, 0]
        return np.concatenate((rays, np.ones_like(depth[..., None])), axis=-1) * depth[..., None]

    def project(self, xyz):
        valid = np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0)
        uv = np.full((*xyz.shape[:-1], 2), np.nan)
        if not valid.any():
            return uv
        if self.distortion is None:
            uv[valid] = xyz[valid, :2] / xyz[valid, 2:3] * self.K.diagonal()[:2] + self.K[:2, 2]
        else:
            uv[valid] = cv2.projectPoints(
                xyz[valid].astype(np.float64), np.zeros(3), np.zeros(3), self.K, self.distortion,
            )[0][:, 0]
        return uv


def read_episode(path):
    with h5py.File(path, "r") as file:
        camera = file["camera_info/camera3"]
        a = camera.attrs
        K = np.array([[a["fx"], 0, a["cx"]], [0, a["fy"], a["cy"]], [0, 0, 1]], dtype=np.float64)
        times = file["timestamps"][:]
        if np.any(np.diff(times) <= 0):
            raise ValueError(f"Non-increasing timestamps in {path}")
        return Episode(
            file["observations/images/camera3"][:],
            file["observations/depth/camera3"][:].astype(np.float32) * a["depth_scale"],
            times - times[0], K, str(a.get("model", "missing")), camera.get("coeffs", np.empty(0))[:],
        )


def seed_queries(rgb, mask, depth, n, strategy, erosion_px, seed):
    inside = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    y, x = np.nonzero(mask & (inside - 0.5 >= erosion_px) & np.isfinite(depth) & (depth > 0))
    rng = np.random.default_rng(seed)
    if strategy == "texture":
        response = cv2.cornerMinEigenVal(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), blockSize=5)[y, x]
        keep = np.argsort(-response, kind="stable")[:max(n, int(np.ceil(len(x) * 0.2)))]
        x, y = x[keep], y[keep]
    if len(x) < n:
        raise ValueError(f"{strategy} with erosion {erosion_px} has {len(x)} seeds for {n} queries")
    xy = np.column_stack((x, y)).astype(np.float32)
    if strategy == "random":
        return xy[rng.choice(len(xy), n, replace=False)]
    pick = np.argmin(np.sum((xy - np.mean(xy, axis=0)) ** 2, axis=1))
    distance = np.full(len(xy), np.inf)
    picks = []
    for _ in range(n):
        picks.append(pick)
        np.minimum(distance, np.sum((xy - xy[pick]) ** 2, axis=1), out=distance)
        pick = distance.argmax()
    return xy[picks]


class OnlineTracker:
    def __init__(self, path, step, device="cuda"):
        sys.path.insert(0, str(ROOT / "third_party/cotracker"))
        from cotracker.predictor import CoTrackerOnlinePredictor

        self.device = device
        self.model = CoTrackerOnlinePredictor(checkpoint=str(path), window_len=16).to(device).eval()
        # Keep the trained positional buffer. Upstream interpolates it to the requested window length.
        self.model.model.window_len = 2 * step
        self.step = step
        self.window = 2 * step

    @torch.inference_mode()
    def start(self, rgb, xy):
        query = np.column_stack((np.zeros(len(xy), dtype=np.float32), xy))
        self.model(self._video(rgb[None]), queries=torch.as_tensor(query, device=self.device)[None], is_first_step=True)

    def _video(self, rgb):
        return torch.from_numpy(rgb).to(self.device).permute(0, 3, 1, 2)[None].float()

    @torch.inference_mode()
    def update(self, rgb):
        xy, vis = self.model(self._video(rgb))
        return xy[0, -len(rgb):].float().cpu().numpy(), vis[0, -len(rgb):].cpu().numpy()


class BootsTapNext:
    """Run the public BootsTAPNext checkpoint with one-frame recurrent updates."""
    step = 1
    window = 1

    def __init__(self, path, device="cuda"):
        sys.path.insert(0, str(ROOT / "third_party/tapnet"))
        from tapnet.tapnext.tapnext_torch import TAPNext

        self.device = device
        self.model = TAPNext(image_size=(256, 256))
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
        self.model = self.model.to(device).eval()

    def start(self, rgb, xy):
        height, width = rgb.shape[:2]
        self.scale = np.array([width, height], dtype=np.float32) / 256
        scaled_yx = (xy / self.scale)[:, ::-1]
        queries = np.column_stack((np.zeros(len(xy), dtype=np.float32), scaled_yx))
        self.queries = torch.as_tensor(queries, device=self.device)[None]
        self.state = None

    @torch.inference_mode()
    def update(self, rgb):
        if len(rgb) != 1:
            raise ValueError("BootsTAPNext expects a single frame per recurrent update")
        frame = cv2.resize(rgb[0], (256, 256), interpolation=cv2.INTER_LINEAR)
        video = torch.from_numpy(frame).to(self.device).float()[None, None] / 127.5 - 1
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            coords, _, logits, self.state = self.model(
                video=video, query_points=self.queries if self.state is None else None, state=self.state,
            )
        xy = coords[0].float().cpu().numpy()[..., ::-1] * self.scale
        return xy, (logits[0, ..., 0] > 0).cpu().numpy()


def update_schedule(n, window, step):
    """Yield [window start, first new observation, exclusive end] at each arrival."""
    first_new = 0
    for start in range(0, n, step):
        end = min(n, start + window)
        yield start, first_new, end
        if end == n:
            break
        first_new = end


def track_episode(tracker, rgb, xy):
    tracker.start(rgb[0], xy)
    tracks, visibility = [], []
    for start, first_new, end in update_schedule(len(rgb), tracker.window, tracker.step):
        uv, vis = tracker.update(rgb[start:end])
        tracks.append(uv[first_new - start:])
        visibility.append(vis[first_new - start:])
    return np.concatenate(tracks), np.concatenate(visibility)


class CupSegmenter:
    def __init__(self, model_id, revision, device="cuda"):
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        self.device = device
        self.dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.processor = Sam2VideoProcessor.from_pretrained(model_id, revision=revision)
        self.model = Sam2VideoModel.from_pretrained(model_id, revision=revision, dtype=self.dtype).to(device).eval()

    @torch.inference_mode()
    def start(self, shape, box):
        self.session = self.processor.init_video_session(
            inference_device=self.device, video_storage_device="cpu", inference_state_device="cpu", dtype=self.dtype,
        )
        self.processor.add_inputs_to_inference_session(
            self.session, frame_idx=0, obj_ids=1, input_boxes=[[list(box)]], original_size=shape,
        )

    @torch.inference_mode()
    def frame(self, rgb):
        inputs = self.processor(images=rgb, return_tensors="pt", device=self.device)
        out = self.model(inference_session=self.session, frame=inputs.pixel_values[0].to(self.dtype))
        mask = self.processor.post_process_masks(
            [out.pred_masks], inputs.original_sizes, binarize=True,
        )[0]
        return mask[0, 0].bool().cpu().numpy()


@contextmanager
def fp32_gold():
    # The upstream DINOv3 adapter opts into BF16 internally even without outer autocast.
    autocast = torch.autocast
    tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32

    def disable_cuda_autocast(device_type, dtype=None, enabled=True, cache_enabled=None):
        return autocast(device_type, dtype=dtype, enabled=enabled and device_type != "cuda",
                        cache_enabled=cache_enabled)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        with patch.object(torch, "autocast", disable_cuda_autocast):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def gold_tracks(model, episode, xy, num_iters=3, voxel_size=0.02):
    rgb, depth, intrinsics = episode.rgb, episode.depth, episode.K
    queries = np.column_stack((np.zeros(len(xy), dtype=np.float32), xy.copy()))
    if episode.distortion is not None:
        height, width = depth.shape[1:]
        mx, my = cv2.initUndistortRectifyMap(
            intrinsics, episode.distortion, None, intrinsics, (width, height), cv2.CV_32FC1,
        )
        rgb = np.stack([cv2.remap(frame, mx, my, cv2.INTER_LINEAR) for frame in rgb])
        depth = np.stack([cv2.remap(frame, mx, my, cv2.INTER_NEAREST) for frame in depth])
        queries[:, 1:] = cv2.undistortPoints(xy[:, None], intrinsics, episode.distortion, P=intrinsics)[:, 0]
    with fp32_gold():
        output = model.infer(
            video=rgb, depths=depth, intrinsics=np.repeat(intrinsics[None], len(rgb), axis=0),
            extrinsics=np.repeat(np.eye(4, dtype=np.float32)[None], len(rgb), axis=0),
            query_points_2d=queries, mode="sparse", num_iters=num_iters, voxel_size=voxel_size,
        )
    xyz = output.query_coords[0].float().cpu().numpy() * output.norm_factor
    visible = output.query_visibs[0].float().cpu().numpy() > 0.5
    return xyz, visible
