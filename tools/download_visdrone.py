"""Download VisDrone2019-DET zips with parallel HTTP range requests.

The official Google Drive/Baidu links are unreachable here, so this downloads
from a HuggingFace mirror (hf-mirror.com) in 8 MB chunks.  Partial chunks are
cached in ``<out_dir>/_parts`` so an interrupted run can resume.

Usage:
    python tools/download_visdrone.py            # train + test-dev
    python tools/download_visdrone.py --only test-dev
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = "E:/Learning/datasets/visdrone/zips"
CHUNK = 8 * 1024 * 1024
WORKERS = 8

FILES = {
    "VisDrone2019-DET-train.zip": {
        "size": 1549875511,
        "url": "https://hf-mirror.com/datasets/DestinyLove/VisDrone2019/resolve/main/VisDrone2019-Task1-DET/VisDrone2019-DET-train.zip",
    },
    "VisDrone2019-DET-test-dev.zip": {
        "size": 311045829,
        "url": "https://hf-mirror.com/datasets/myn0908/Visdrone2019DET/resolve/main/VisDrone2019-DET-test-dev.zip",
    },
}


def fetch_chunk(url: str, start: int, end: int, path: str, retries: int = 6) -> int:
    if os.path.exists(path) and os.path.getsize(path) == end - start + 1:
        return end - start + 1
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status}")
                data = resp.read()
            if len(data) != end - start + 1:
                raise RuntimeError(f"short read {len(data)} != {end - start + 1}")
            tmp = path + ".tmp"
            with open(tmp, "wb") as handle:
                handle.write(data)
            os.replace(tmp, path)
            return len(data)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 + attempt * 2)
    raise RuntimeError(f"chunk {start}-{end} failed: {last}")


def download(name: str, spec: dict) -> None:
    os.makedirs(ROOT, exist_ok=True)
    parts_dir = os.path.join(ROOT, "_parts", name.replace(".zip", ""))
    os.makedirs(parts_dir, exist_ok=True)
    out_path = os.path.join(ROOT, name)
    size = spec["size"]
    if os.path.exists(out_path) and os.path.getsize(out_path) == size:
        print(f"[skip] {name} already complete ({size} bytes)", flush=True)
        return
    chunks = []
    start = 0
    idx = 0
    while start < size:
        end = min(start + CHUNK, size) - 1
        chunks.append((idx, start, end, os.path.join(parts_dir, f"part_{idx:05d}")))
        start = end + 1
        idx += 1
    total = len(chunks)
    done = 0
    t0 = time.time()
    print(f"[start] {name}: {size / 1e6:.1f} MB in {total} chunks", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch_chunk, spec["url"], s, e, p): (i, s, e, p)
                   for i, s, e, p in chunks}
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 5 == 0 or done == total:
                elapsed = time.time() - t0
                mb = done * CHUNK / 1e6
                rate = (done * CHUNK / 1e6) / elapsed if elapsed else 0
                print(f"  {done}/{total} chunks, ~{min(mb, size / 1e6):.0f} MB, "
                      f"{rate:.2f} MB/s, elapsed {elapsed:.0f}s", flush=True)
    # concatenate in order
    with open(out_path, "wb") as out:
        for i, s, e, p in chunks:
            with open(p, "rb") as part:
                while True:
                    buf = part.read(16 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
    got = os.path.getsize(out_path)
    if got != size:
        raise SystemExit(f"[FAIL] {name}: got {got} bytes, expected {size}")
    print(f"[done] {name}: {got} bytes, {time.time() - t0:.0f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None,
                        help="file names to download; default: train + test-dev")
    args = parser.parse_args()
    names = args.only if args.only else list(FILES)
    for name in names:
        download(name, FILES[name])
    return 0


if __name__ == "__main__":
    sys.exit(main())
