"""Fetch the first complete HDF5 member of each pinned clutter archive."""
import argparse
import shutil
import tarfile
from pathlib import Path

import requests

REVISION = "baf61582e3e475ea614a638cd316eeb4a4433eeb"
BASE = f"https://huggingface.co/datasets/mzxuan/real_world_data/resolve/{REVISION}"
TASK = "put_cup_in_bowl_amir"


def fetch(output: Path, condition: str):
    url = f"{BASE}/{TASK}/{condition}/{TASK}_{condition}.tar"
    output.mkdir(parents=True, exist_ok=True)
    dest = output / f"{condition}.hdf5"
    with requests.get(url, headers={"Range": "bytes=0-1048575"}, timeout=90, stream=True) as prefix:
        prefix.raise_for_status()
        if prefix.status_code != 206:
            raise RuntimeError("Server did not honor the TAR prefix range")
        with tarfile.open(fileobj=prefix.raw, mode="r|") as archive:
            member = next(item for item in archive if item.isfile() and item.name.endswith(".hdf5"))
    start, size = member.offset_data, member.size
    end = start + size - 1
    if not dest.exists() or dest.stat().st_size != size:
        headers = {"Range": f"bytes={start}-{end}"}
        with requests.get(url, params={"member": member.name}, headers=headers, timeout=120, stream=True) as response:
            response.raise_for_status()
            if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
                f"bytes {start}-{end}/"
            ):
                raise RuntimeError(f"Server did not honor the range for {member.name}")
            temporary = dest.with_suffix(".part")
            with temporary.open("wb") as handle:
                shutil.copyfileobj(response.raw, handle)
            if temporary.stat().st_size != size:
                raise IOError(f"Incomplete download of {member.name}")
            temporary.replace(dest)
    print(f"{condition}: {member.name} -> {dest}", flush=True)
    dest.with_suffix(".source").write_text(f"{url}\n{member.name}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conditions", nargs="*", metavar="CONDITION")
    parser.add_argument("--output", default=Path("data/cup_bench"), type=Path)
    args = parser.parse_args()
    for condition in args.conditions or ("d1", "d2", "d3"):
        if condition not in ("d1", "d2", "d3"):
            parser.error(f"unknown condition {condition!r}. Use d1, d2 or d3.")
        fetch(args.output, condition)
