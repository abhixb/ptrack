"""Decode clip frames from the LeRobot v3 concatenated AV1 videos and write inspect_report.md.

Per selected clip, caches to cache/<ep>/: top.npy (cropped uint8 [T,H,W,3]), wrist.npy, top_full0.png,
state.npy, action.npy, ee_pos.npy (25 Hz).
"""
import time

import av
import cv2
import numpy as np
import pandas as pd

from common import (CACHE, CROP, DATA, FPS, OUT, ROOT, close_events, ee_at_25hz, episode_arrays,
                    load_ee_episode, load_episode_meta, load_frames_table, md_table)

CAMS = ("top", "right_wrist")


def video_path(row: pd.Series, cam: str):
    key = f"observation.images.{cam}"
    return DATA / "videos" / key / f"chunk-{int(row[f'videos/{key}/chunk_index']):03d}" / \
        f"file-{int(row[f'videos/{key}/file_index']):03d}.mp4"


def decode_episode(row: pd.Series, cam: str) -> np.ndarray:
    key = f"videos/observation.images.{cam}"
    t0, n = float(row[f"{key}/from_timestamp"]), int(row["length"])
    with av.open(str(video_path(row, cam))) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        container.seek(int(max(t0 - 1.0, 0) / stream.time_base), stream=stream, backward=True)
        frames = []
        for frame in container.decode(stream):
            t = float(frame.pts * stream.time_base)
            if t < t0 - 0.5 / FPS:
                continue
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == n:
                break
    return np.stack(frames)


def crop(frames: np.ndarray) -> np.ndarray:
    x, y, w, h = CROP
    return frames[:, y:y + h, x:x + w]


def main():
    meta = load_episode_meta()
    frames_tbl = load_frames_table()
    episodes = pd.read_csv(ROOT / "data" / "episodes.csv")
    clips = pd.read_csv(OUT / "clips.csv")

    decode_rows = []
    for _, clip in clips.iterrows():
        ep = int(clip.episode_index)
        row = meta[meta.episode_index == ep].iloc[0]
        out = CACHE / str(ep)
        out.mkdir(parents=True, exist_ok=True)
        state, action = episode_arrays(frames_tbl, ep)
        np.save(out / "state.npy", state)
        np.save(out / "action.npy", action)
        np.save(out / "ee_pos.npy", ee_at_25hz(load_ee_episode(clip.ee_id), len(state)))
        for cam in CAMS:
            tic = time.time()
            frames = decode_episode(row, cam)
            dt = time.time() - tic
            assert len(frames) == len(state), (ep, cam, len(frames), len(state))
            if cam == "top":
                cv2.imwrite(str(out / "top_full0.png"), frames[0][..., ::-1])
                frames = crop(frames)
            np.save(out / f"{'top' if cam == 'top' else 'wrist'}.npy", frames)
            decode_rows.append(dict(ep=ep, cam=cam, frames=len(frames), shape="x".join(map(str, frames.shape[1:])),
                                    mean=float(frames.mean()), fps=len(frames) / dt))
        print(f"ep {ep}: {len(state)} frames cached")

    write_inspect_report(meta, frames_tbl, episodes, clips, pd.DataFrame(decode_rows))


def write_inspect_report(meta, frames_tbl, episodes, clips, decode):
    import json
    info = json.load(open(DATA / "meta" / "info.json"))
    feats = info["features"]
    st = np.stack(frames_tbl["observation.state"].to_numpy())
    act = np.stack(frames_tbl["action"].to_numpy())

    lines = ["# inspect_report: Dimios45/yam-pick-duster-200", ""]
    lines += ["## Schema check (meta/info.json vs dataset card)", "",
              "| item | card | found |", "|---|---|---|",
              f"| format | LeRobot v3.0 | {info['codebase_version']} |",
              f"| episodes | 200 | {info['total_episodes']} |",
              f"| total frames | 76,307 | {info['total_frames']:,} |",
              f"| fps | 25 | {info['fps']} |",
              f"| state | float32 (7,) | {feats['observation.state']['dtype']} {tuple(feats['observation.state']['shape'])} {feats['observation.state']['names']} |",
              f"| action | float32 (7,) | {feats['action']['dtype']} {tuple(feats['action']['shape'])} |",
              f"| top cam | 640x480 AV1 | {feats['observation.images.top']['shape']} {feats['observation.images.top']['info']['video.codec']} |",
              f"| wrist cam | 640x480 AV1 | {feats['observation.images.right_wrist']['shape']} {feats['observation.images.right_wrist']['info']['video.codec']} |",
              f"| episode length | 109-280 frames | {meta.length.min()}-{meta.length.max()} frames (median {int(meta.length.median())}) at 25 Hz |",
              f"| gripper range | 0 open, 1 closed | state [{st[:, 6].min():.2f}, {st[:, 6].max():.2f}], action [{act[:, 6].min():.2f}, {act[:, 6].max():.2f}] |",
              ""]
    n_close = episodes.n_close.value_counts().sort_index().to_dict()
    lines += ["## Discrepancies", "",
              "- **Episode length**: the card's `109-280 frames` is the 10 Hz count of the -ee twin. At 25 Hz the joint "
              f"dataset is {meta.length.min()}-{meta.length.max()} frames (median {int(meta.length.median())}). "
              "Durations agree (10.8-28 s).",
              "- **Episode ids**: the joint dataset has no timestamp ids. They come from the -ee directory names; "
              "sorted order maps 1:1 to `episode_index` (median duration error "
              f"{episodes.dur_err.median() * 1000:.0f} ms).",
              f"- **Close events** (commanded gripper, close >0.5 / open <0.3 hysteresis): {n_close}. "
              "The measured gripper stalls at ~0.47 on the duster, so measured-state detection misses 12 grasps. "
              f"Two-close (re-grasp) episodes: {episodes[episodes.n_close == 2].episode_index.tolist()} "
              f"({(episodes.n_close == 2).sum()}, card says 14).",
              "- **Episode 168** (`20260818T021633523427`): 14 close events and the -ee log covers only "
              f"{episodes.dur_ee[168]:.1f} s of {episodes.dur_joint[168]:.1f} s. Excluded together with the 2 aborted takes.",
              "- **Sittings**: all ids are dated 2026-08-18 (UTC); a 23 min gap between episode 99 and 100 marks the sitting split.",
              ""]
    lines += ["## Decode check (selected clips, PyAV + libdav1d)", "",
              "| episode | camera | frames | stored shape | mean px | decode fps |", "|---|---|---|---|---|---|"]
    for _, r in decode.iterrows():
        lines.append(f"| {r.ep} | {r.cam} | {r.frames} | {r['shape']} | {r['mean']:.1f} | {r.fps:.0f} |")
    lines += ["", "Top frames are stored cropped (x=42, y=28, w=598, h=414); wrist frames uncropped.", ""]
    lines += ["## Selected clips", "", md_table(clips[["role", "episode_index", "ee_id", "frames", "n_close", "grasp_frame",
                                                     "release_frame", "grasp_x", "grasp_y", "grasp_z"]]), ""]
    lines += ["## All episodes", "",
              md_table(episodes[["episode_index", "ee_id", "frames", "n_close", "grasp_frame", "release_frame", "sitting",
                                 "bad", "ee_mismatch"]]), ""]
    (OUT / "inspect_report.md").write_text("\n".join(lines))
    print("wrote", OUT / "inspect_report.md")


if __name__ == "__main__":
    main()
