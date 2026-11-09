import glob
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yam-pick-duster-200"
DATA_EE = ROOT / "data" / "yam-pick-duster-200-ee"
OUT = ROOT / "outputs"
CACHE = ROOT / "cache"

FPS = 25
FPS_EE = 10
CROP = (42, 28, 598, 414)  # x, y, w, h on the 640x480 top image
BAD_EPISODES = {"20260818T004003534366", "20260818T005359521504"}
SITTING_SPLIT = 100  # first episode index of the second sitting (23 min gap in ids)


class _NumpyOnlyUnpickler(pickle.Unpickler):
    _allowed = ("numpy", "builtins", "collections")

    def find_class(self, module, name):
        if module.split(".")[0] in self._allowed:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_ee_episode(ee_id: str) -> dict:
    with open(DATA_EE / ee_id / "data.pkl", "rb") as f:
        raw = _NumpyOnlyUnpickler(f).load()
    obs = raw["observations"]
    return {
        "t": np.asarray(raw["timestamps"], dtype=np.float64),
        "pos": np.stack([o["arm_pos"] for o in obs]),
        "quat": np.stack([o["arm_quat"] for o in obs]),
        "gripper": np.array([o["gripper_pos"][0] for o in obs]),
    }


def ee_ids() -> list[str]:
    return sorted(p.parent.name for p in DATA_EE.glob("*/data.pkl"))


def load_episode_meta() -> pd.DataFrame:
    files = sorted(glob.glob(str(DATA / "meta/episodes/chunk-000/*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in files]).sort_values("episode_index").reset_index(drop=True)


def load_frames_table() -> pd.DataFrame:
    files = sorted(glob.glob(str(DATA / "data/chunk-000/*.parquet")))
    cols = ["observation.state", "action", "timestamp", "frame_index", "episode_index"]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files]).reset_index(drop=True)


def episode_arrays(frames: pd.DataFrame, ep: int) -> tuple[np.ndarray, np.ndarray]:
    rows = frames[frames.episode_index == ep].sort_values("frame_index")
    state = np.stack(rows["observation.state"].to_numpy()).astype(np.float32)
    action = np.stack(rows["action"].to_numpy()).astype(np.float32)
    return state, action


def close_events(gripper: np.ndarray, close_at: float = 0.5, open_at: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """Close/open frames of a gripper signal, with hysteresis so chatter is not counted.

    Use the commanded gripper: the measured one stalls near 0.47 when the duster blocks the fingers.
    """
    closes, opens, closed = [], [], False
    for i, g in enumerate(gripper):
        if not closed and g > close_at:
            closed = True
            closes.append(i)
        elif closed and g < open_at:
            closed = False
            opens.append(i)
    return np.asarray(closes, dtype=int), np.asarray(opens, dtype=int)


def ee_at_25hz(ee: dict, n_frames: int) -> np.ndarray:
    """Linearly resample EE position from 10 Hz onto the 25 Hz frame grid."""
    t_ee = ee["t"] - ee["t"][0]
    t = np.arange(n_frames) / FPS
    return np.stack([np.interp(t, t_ee, ee["pos"][:, k]) for k in range(3)], axis=-1)


def md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    fmt = lambda v: format(v, floatfmt) if isinstance(v, float) else str(v)
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)
