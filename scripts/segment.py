"""Grounded-SAM-2 object masks on the cropped top view: Grounding-DINO boxes -> SAM2.1 masks, every N frames.

Writes cache/<ep>/masks.npz: keyframes [K], masks [K, 2, H, W] (0 = duster, 1 = box), scores [K, 2], boxes [K, 2, 4].
A missing detection leaves an empty mask and score 0.
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

from common import CACHE

PROMPTS = ("blue duster", "red box")
DINO = "IDEA-Research/grounding-dino-base"
MAX_AREA_GROWTH = 3.0  # vs the frame-0 box; larger boxes have swallowed the gripper or a robot
MIN_COLOR_FRAC = 0.4


def color_mask(image: np.ndarray, obj: int) -> np.ndarray:
    """Hue gates measured on frame-0 masks: duster H~100-115, box H<10 or >165 (OpenCV hue)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, sat = hsv[..., 0], hsv[..., 1]
    if obj == 0:
        return (h >= 95) & (h <= 120) & (sat > 90)
    return ((h <= 10) | (h >= 165)) & (sat > 90)


def gate_masks(image, boxes, scores, masks, ref_area):
    """Drop detections that grew implausibly or are not the object's colour; trim duster masks to blue pixels.

    The box mask is not trimmed: its dark interior is part of the object.
    """
    for o in range(len(PROMPTS)):
        if scores[o] == 0:
            continue
        area = (boxes[o, 2] - boxes[o, 0]) * (boxes[o, 3] - boxes[o, 1])
        col = color_mask(image, o)
        if o == 0:
            masks[o] &= cv2.dilate(col.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            frac = col[masks[o]].mean() if masks[o].any() else 0.0
        else:
            ring = masks[o] & ~(cv2.erode(masks[o].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
            frac = col[ring].mean() if ring.any() else 0.0
        if (ref_area[o] > 0 and area > MAX_AREA_GROWTH * ref_area[o]) or frac < MIN_COLOR_FRAC or not masks[o].any():
            masks[o] = False
            scores[o] = 0.0
    return masks, scores


def color_fallback(image, ref_px):
    """Largest blue component, used when Grounding-DINO misses the duster (e.g. lying inside the box)."""
    col = color_mask(image, 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(col, connectivity=8)
    if n < 2 or ref_px == 0:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = stats[k, cv2.CC_STAT_AREA]
    if not (0.3 * ref_px <= area <= 2.0 * ref_px):
        return None
    x, y, w, h = stats[k, :4]
    return lab == k, np.array([x, y, x + w, y + h], np.float32)
SAM = "facebook/sam2.1-hiera-large"


class GroundedSam2:
    def __init__(self, device="cuda", box_thresh=0.3, text_thresh=0.25, max_area=0.15):
        self.device = device
        self.box_thresh, self.text_thresh, self.max_area = box_thresh, text_thresh, max_area
        self.dino_proc = AutoProcessor.from_pretrained(DINO)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(device).eval()
        self.sam_proc = Sam2Processor.from_pretrained(SAM)
        self.sam = Sam2Model.from_pretrained(SAM).to(device).eval()

    @torch.inference_mode()
    def detect(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H, W = image.shape[:2]
        text = ". ".join(PROMPTS) + "."
        inputs = self.dino_proc(images=image, text=text, return_tensors="pt").to(self.device)
        out = self.dino(**inputs)
        res = self.dino_proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=self.box_thresh, text_threshold=self.text_thresh, target_sizes=[(H, W)])[0]
        labels = res.get("text_labels", res.get("labels"))
        boxes = np.zeros((len(PROMPTS), 4), np.float32)
        scores = np.zeros(len(PROMPTS), np.float32)
        for box, score, label in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), labels):
            area = (box[2] - box[0]) * (box[3] - box[1]) / (H * W)
            if area > self.max_area:
                continue
            for k, prompt in enumerate(PROMPTS):
                if prompt.split()[-1] in str(label) and score > scores[k]:
                    boxes[k], scores[k] = box, score
        return boxes, scores

    @torch.inference_mode()
    def segment(self, image: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        H, W = image.shape[:2]
        masks = np.zeros((len(PROMPTS), H, W), bool)
        found = np.flatnonzero(scores > 0)
        if len(found) == 0:
            return masks
        inputs = self.sam_proc(images=image, input_boxes=[[boxes[k].tolist() for k in found]],
                               return_tensors="pt").to(self.device)
        out = self.sam(**inputs, multimask_output=False)
        pred = self.sam_proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        masks[found] = pred[:, 0].numpy().astype(bool)
        return masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, required=True)
    ap.add_argument("--every", type=int, default=16)
    args = ap.parse_args()

    cache = CACHE / str(args.ep)
    top = np.load(cache / "top.npy", mmap_mode="r")
    keyframes = np.arange(0, len(top), args.every)

    torch.cuda.reset_peak_memory_stats()
    gsam = GroundedSam2()
    tic = time.time()
    all_masks, all_scores, all_boxes = [], [], []
    raw_detected = []
    ref_area = np.zeros(len(PROMPTS))
    ref_px = 0
    fallback = []
    for t in keyframes:
        img = np.ascontiguousarray(top[t])
        boxes, scores = gsam.detect(img)
        raw_detected.append(scores > 0)
        masks = gsam.segment(img, boxes, scores)
        masks, scores = gate_masks(img, boxes, scores, masks, ref_area)
        used = False
        if scores[0] == 0:
            fb = color_fallback(img, ref_px)
            if fb is not None:
                masks[0], boxes[0], scores[0], used = fb[0], fb[1], 0.01, True
        elif ref_px == 0:
            ref_px = int(masks[0].sum())
        fallback.append(used)
        for o in range(len(PROMPTS)):
            if ref_area[o] == 0 and scores[o] > 0:
                ref_area[o] = (boxes[o, 2] - boxes[o, 0]) * (boxes[o, 3] - boxes[o, 1])
        all_masks.append(masks)
        all_scores.append(scores)
        all_boxes.append(boxes)
    elapsed = time.time() - tic

    masks = np.stack(all_masks)
    np.savez_compressed(cache / "masks.npz", keyframes=keyframes, masks=masks, scores=np.stack(all_scores),
                        boxes=np.stack(all_boxes), prompts=np.array(PROMPTS), color_fallback=np.array(fallback))
    diag = {"episode": args.ep, "keyframes": len(keyframes), "seconds": elapsed,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
            "raw_detected_frac": np.stack(raw_detected).mean(0).tolist(),
            "detected_frac": (np.stack(all_scores) > 0).mean(0).tolist(),
            "duster_color_fallback_frac": float(np.mean(fallback)),
            "mask_px_frame0": masks[0].reshape(len(PROMPTS), -1).sum(1).tolist()}
    (cache / "masks.json").write_text(json.dumps(diag, indent=2))
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
