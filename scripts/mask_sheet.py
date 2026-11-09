"""Contact sheet of keyframe masks (duster blue, box red) for visual QA."""
import sys

import cv2
import numpy as np

from common import CACHE, OUT

ep = int(sys.argv[1])
cache = CACHE / str(ep)
seg = np.load(cache / "masks.npz")
top = np.load(cache / "top.npy", mmap_mode="r")
tiles = []
for k, t in enumerate(seg["keyframes"]):
    img = cv2.cvtColor(np.ascontiguousarray(top[t]), cv2.COLOR_RGB2BGR)
    for o, col in ((0, (255, 140, 0)), (1, (0, 0, 255))):
        m = seg["masks"][k, o]
        img[m] = (0.5 * img[m] + 0.5 * np.array(col)).astype(np.uint8)
        if seg["scores"][k, o] > 0:
            x0, y0, x1, y1 = seg["boxes"][k, o].astype(int)
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
    cv2.putText(img, f"f{t} d{seg['scores'][k, 0]:.2f} b{seg['scores'][k, 1]:.2f}", (6, 24), 0, 0.7, (255, 255, 255), 2)
    tiles.append(cv2.resize(img, (299, 207)))
while len(tiles) % 6:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)]
cv2.imwrite(str(OUT / str(ep) / "masks_sheet.jpg") if (OUT / str(ep)).exists() else str(cache / "masks_sheet.jpg"),
            np.concatenate(rows, 0))
