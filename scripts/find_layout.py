"""Rank episodes by how far left the box and how far right the duster sit in frame 0 of the cropped top view."""
import cv2
import numpy as np
import pandas as pd

from common import OUT, ROOT
from extract_clips import crop, decode_episode
from segment import color_mask
from common import load_episode_meta

meta = load_episode_meta()
eps = pd.read_csv(ROOT / "data" / "episodes.csv").set_index("episode_index")
rows = []
for _, r in meta.iterrows():
    ep = int(r.episode_index)
    e = eps.loc[ep]
    if e.bad or e.ee_mismatch or e.n_close != 1:
        continue
    r0 = r.copy()
    r0["length"] = 1
    img = crop(decode_episode(r0, "top"))[0]
    W = img.shape[1]
    xs = []
    for o in (0, 1):
        m = color_mask(img, o).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else None
        xs.append(cen[k][0] / W if k is not None and st[k, cv2.CC_STAT_AREA] > 300 else np.nan)
    rows.append(dict(ep=ep, duster_x=xs[0], box_x=xs[1], frames=int(r.length)))
df = pd.DataFrame(rows).dropna()
df["spread"] = df.duster_x - df.box_x
df = df.sort_values("spread", ascending=False)
df.to_csv(OUT / "layout_rank.csv", index=False)
print(df.head(8).to_string(index=False))
