"""Align the joint dataset with its EE twin and pick the 5 clips for tracking."""
import json

import numpy as np
import pandas as pd

from common import (BAD_EPISODES, FPS, OUT, ROOT, SITTING_SPLIT, close_events, ee_ids,
                    episode_arrays, load_ee_episode, load_episode_meta, load_frames_table)


def farthest_points(xy: np.ndarray, k: int) -> list[int]:
    picked = [int(np.argmax(np.linalg.norm(xy - xy.mean(0), axis=1)))]
    while len(picked) < k:
        d = np.min(np.linalg.norm(xy[:, None] - xy[picked][None], axis=-1), axis=1)
        picked.append(int(np.argmax(d)))
    return picked


def main():
    meta = load_episode_meta()
    frames = load_frames_table()
    ids = ee_ids()
    assert len(ids) == len(meta) == 200, (len(ids), len(meta))

    rows = []
    for ep, ee_id in zip(meta.episode_index, ids):
        state, action = episode_arrays(frames, ep)
        ee = load_ee_episode(ee_id)
        closes, opens = close_events(action[:, 6])
        grasp = int(closes[0]) if len(closes) else -1
        release = int(next((o for o in opens if o > grasp), -1)) if grasp >= 0 else -1
        k = min(round(grasp / FPS * 10), len(ee["pos"]) - 1) if grasp >= 0 else -1
        rows.append(dict(
            episode_index=int(ep), ee_id=ee_id, frames=len(state),
            dur_joint=len(state) / FPS, dur_ee=ee["t"][-1] - ee["t"][0] + 0.1,
            n_close=len(closes), grasp_frame=grasp, release_frame=release,
            grasp_x=ee["pos"][k, 0] if k >= 0 else np.nan, grasp_y=ee["pos"][k, 1] if k >= 0 else np.nan,
            grasp_z=ee["pos"][k, 2] if k >= 0 else np.nan,
            sitting=1 if ep < SITTING_SPLIT else 2, bad=ee_id in BAD_EPISODES,
        ))
    df = pd.DataFrame(rows)
    df["dur_err"] = (df.dur_joint - df.dur_ee).abs()
    df["ee_mismatch"] = df.dur_err > 0.5
    df.to_csv(ROOT / "data" / "episodes.csv", index=False)

    valid = df[~df.bad & ~df.ee_mismatch & (df.n_close >= 1)]
    single = valid[(valid.n_close == 1) & (valid.sitting == 1)]
    spread = single.iloc[farthest_points(single[["grasp_x", "grasp_y"]].to_numpy(), 3)]
    regrasp = valid[valid.n_close == 2].iloc[[0]]
    second = valid[(valid.sitting == 2) & (valid.n_close == 1)]
    centre = valid[["grasp_x", "grasp_y"]].median().to_numpy()
    second = second.iloc[[int(np.argmin(np.linalg.norm(second[["grasp_x", "grasp_y"]].to_numpy() - centre, axis=1)))]]

    picks = pd.concat([spread.assign(role="spread"), regrasp.assign(role="regrasp"), second.assign(role="sitting2")])
    OUT.mkdir(exist_ok=True)
    picks.to_csv(OUT / "clips.csv", index=False)

    print(df[["frames", "dur_err", "n_close"]].describe().to_string())
    print("close-event histogram:", df.n_close.value_counts().sort_index().to_dict())
    print("ee duration mismatch:", df[df.ee_mismatch][["episode_index", "ee_id", "dur_joint", "dur_ee"]].to_dict("records"))
    print("bad flagged:", df[df.bad][["episode_index", "ee_id", "n_close"]].to_dict("records"))
    print(picks[["role", "episode_index", "ee_id", "frames", "n_close", "grasp_frame", "release_frame",
                 "grasp_x", "grasp_y", "grasp_z"]].to_string())
    json.dump({"episode_ids": df.ee_id.tolist()}, open(ROOT / "data" / "episode_ids.json", "w"))


if __name__ == "__main__":
    main()
