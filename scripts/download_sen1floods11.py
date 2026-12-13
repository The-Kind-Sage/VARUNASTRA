"""Download the Sen1Floods11 v1.1 hand-labeled subset over plain HTTPS (no gsutil needed).

Lists objects with the public GCS JSON API and fetches them from storage.googleapis.com.
Parallel, resumable (files whose size already matches are skipped), retried, and atomic
(each file is written to ``<name>.part`` and renamed when complete).

Usage (from the project root):
    python scripts/download_sen1floods11.py                         # S1Hand S2Hand LabelHand + splits
    python scripts/download_sen1floods11.py --modalities S1Hand LabelHand
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "sen1floods11"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FILE_URL = f"https://storage.googleapis.com/{BUCKET}/"
HANDLABELED = "v1.1/data/flood_events/HandLabeled/"
SPLITS_PREFIX = "v1.1/splits/flood_handlabeled/"
MODALITIES = ("S1Hand", "S2Hand", "LabelHand")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "sen1floods11-downloader/1.0"


def _get(url: str, timeout: float = 60.0):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=timeout)


def list_objects(prefix: str) -> list[tuple[str, int]]:
    """Return [(object_name, size_bytes)] under ``prefix``, following nextPageToken."""
    objects, token = [], None
    while True:
        params = {"prefix": prefix, "fields": "items(name,size),nextPageToken", "maxResults": "1000"}
        if token:
            params["pageToken"] = token
        with _get(f"{LIST_URL}?{urllib.parse.urlencode(params)}") as r:
            page = json.load(r)
        for item in page.get("items", []):
            if not item["name"].endswith("/"):  # skip "folder" placeholder objects
                objects.append((item["name"], int(item["size"])))
        token = page.get("nextPageToken")
        if not token:
            return objects


def download_one(name: str, size: int, out_root: Path, retries: int) -> str:
    """Download one object. Returns 'skipped' or 'downloaded'; raises after ``retries`` failures."""
    dest = out_root / Path(*name.split("/"))
    if dest.exists() and dest.stat().st_size == size:
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = FILE_URL + urllib.parse.quote(name, safe="/")
    for attempt in range(1, retries + 1):
        try:
            with _get(url, timeout=120) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            got = part.stat().st_size
            if got != size:
                raise IOError(f"size mismatch: got {got}, expected {size}")
            os.replace(part, dest)
            return "downloaded"
        except Exception as e:  # network hiccup, truncated read, ...
            if attempt == retries:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"{name}: failed after {retries} attempts ({e})") from e
            time.sleep(min(2 ** attempt, 30))
    raise AssertionError("unreachable")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "sen1floods11",
                   help="local root; bucket paths (v1.1/...) are mirrored below it")
    p.add_argument("--modalities", nargs="+", default=list(MODALITIES), choices=MODALITIES)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--retries", type=int, default=5)
    args = p.parse_args(argv)

    prefixes = [SPLITS_PREFIX] + [f"{HANDLABELED}{m}/" for m in args.modalities]
    todo: list[tuple[str, int]] = []
    for prefix in prefixes:
        objs = list_objects(prefix)
        print(f"{prefix}: {len(objs)} files, {sum(s for _, s in objs) / 1e6:.0f} MB", flush=True)
        todo += objs

    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, n, s, args.out, args.retries): n for n, s in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                counts[fut.result()] += 1
            except Exception as e:
                counts["failed"] += 1
                print(f"ERROR {e}", file=sys.stderr, flush=True)
            if i % 50 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {counts}  {time.time() - t0:.0f}s", flush=True)

    print(f"Done -> {args.out.resolve()}  {counts}")
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
