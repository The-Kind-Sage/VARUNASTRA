"""Download the hand-labeled Sen1Floods11 subset over plain HTTPS (no gsutil / Cloud SDK needed).
Works on Windows, Linux and macOS. Re-running skips files that are already complete.

    python scripts/download_sen1floods11.py --dest data/sen1floods11
    python scripts/download_sen1floods11.py --dest data/sen1floods11 --modalities S1Hand LabelHand   # radar only, smaller
"""
import argparse
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BUCKET = "sen1floods11"
LIST_URL = "https://storage.googleapis.com/storage/v1/b/{b}/o?prefix={p}&fields=items(name,size),nextPageToken{t}"
FILE_URL = "https://storage.googleapis.com/{b}/{name}"
HAND = "v1.1/data/flood_events/HandLabeled/"
SPLITS = "v1.1/splits/flood_handlabeled/"


def list_objects(prefix):
    out, token = [], None
    while True:
        t = f"&pageToken={urllib.parse.quote(token)}" if token else ""
        url = LIST_URL.format(b=BUCKET, p=urllib.parse.quote(prefix, safe=""), t=t)
        with urllib.request.urlopen(url, timeout=60) as r:
            page = json.load(r)
        out += [(o["name"], int(o["size"])) for o in page.get("items", []) if not o["name"].endswith("/")]
        token = page.get("nextPageToken")
        if not token:
            return out


def fetch(name, size, dest_root):
    rel = name[len("v1.1/"):]
    path = os.path.join(dest_root, "v1.1", *rel.split("/"))
    if os.path.exists(path) and os.path.getsize(path) == size:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    url = FILE_URL.format(b=BUCKET, name=urllib.parse.quote(name))
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, path)
            return size
        except Exception as e:  # network hiccup: retry
            if attempt == 2:
                raise RuntimeError(f"failed {name}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/sen1floods11")
    ap.add_argument("--modalities", nargs="+", default=["S1Hand", "S2Hand", "LabelHand"],
                    help="sub-folders of HandLabeled to fetch")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    objs = list_objects(SPLITS)
    for m in a.modalities:
        objs += list_objects(HAND + m + "/")
    total = sum(s for _, s in objs)
    print(f"{len(objs)} files, {total / 1e9:.2f} GB -> {os.path.abspath(a.dest)}")

    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i, n in enumerate(ex.map(lambda o: fetch(o[0], o[1], a.dest), objs), 1):
            done += n or 0
            if i % 100 == 0 or i == len(objs):
                print(f"  {i}/{len(objs)} files checked, {done / 1e6:.0f} MB downloaded")
    print("done")


if __name__ == "__main__":
    main()
