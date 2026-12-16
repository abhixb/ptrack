"""Read a small HDF5 sample from uncompressed episode archives using HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tarfile

import requests
from urllib3.exceptions import HTTPError

MIB = 1 << 20


def span(url, start, length):
    end = start + length - 1
    response = requests.get(url, params={"round3_range": start}, timeout=(15, 75), stream=True,
                            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
        f"bytes {start}-{end}/"
    ):
        response.close()
        raise IOError(f"Archive range {start}-{end} was ignored")
    return response


def tar_headers(url, start, length=MIB):
    for attempt in range(3):
        try:
            with span(url, start, length) as response:
                data = response.content
            break
        except (OSError, requests.RequestException, HTTPError):
            if attempt == 2:
                return None
    headers = []
    for offset in range(0, len(data), 512):
        block = data[offset:offset + 512]
        if block[257:262] == b"ustar":
            try:
                member = tarfile.TarInfo.frombuf(block, "utf-8", "replace")
            except tarfile.HeaderError:
                continue
            if member.name.startswith("data/"):
                headers.append((start + offset, member))
    return headers


def refine(url, lo, hi):
    while hi - lo > MIB:
        middle = (lo + hi) // (2 * MIB) * MIB
        candidates = tar_headers(url, middle)
        if candidates is None:
            return []
        direct = [(offset, member) for offset, member in candidates if member.name.endswith(".hdf5")]
        if direct:
            return direct
        if candidates:
            lo = middle
        else:
            hi = middle
    near = tar_headers(url, max(0, lo - MIB), hi - lo + 3 * MIB) or []
    return [(offset, member) for offset, member in near if member.name.endswith(".hdf5")]


def discover(url, existing):
    # Between HDF5 members, hundreds of PNG records supply nearby TAR headers.
    coarse = list(range(192 * MIB, 3072 * MIB, 48 * MIB))
    with ThreadPoolExecutor(max_workers=6) as pool:
        probes = list(pool.map(lambda offset: tar_headers(url, offset), coarse))
    candidates = {offset: member for batch in probes if batch for offset, member in batch
                  if member.name.endswith(".hdf5")}
    brackets = [(start, coarse[i + 1]) for i, start in enumerate(coarse[:-1])
                if probes[i] and probes[i + 1] == []]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pair in pool.map(lambda bounds: refine(url, *bounds), brackets):
            candidates.update(pair)
    return [(offset, member) for offset, member in sorted(candidates.items())
            if Path(member.name).name not in existing]


def download_member(url, folder, offset, member):
    path = folder / Path(member.name).name
    if path.exists():
        return path
    temporary = path.with_suffix(".range.part")
    for attempt in range(3):
        try:
            with span(url, offset + 512, member.size) as response, temporary.open("wb") as handle:
                shutil.copyfileobj(response.raw, handle, length=MIB)
            if temporary.stat().st_size != member.size:
                raise IOError(f"Short read for {member.name}")
            temporary.replace(path)
            print(f"Phase 6 range download {folder.name} {path.name}", flush=True)
            return path
        except (OSError, requests.RequestException, HTTPError):
            if attempt == 2:
                raise
    return path
