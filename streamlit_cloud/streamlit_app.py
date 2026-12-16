"""Entry point for Streamlit Community Cloud.

Point the app at `streamlit_cloud/streamlit_app.py`. Streamlit Cloud installs the CPU-only
dependencies in this folder's requirements.txt. On first start this script downloads, once:
  * the released checkpoints (GitHub release v1.0) into runs/<name>/best.pt, and
  * a small set of held-out Sen1Floods11 chips (public GCS bucket) with matching split files,
then runs the normal dashboard in ../app/streamlit_app.py unchanged.
"""
import csv
import os
import runpy
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/The-Kind-Sage/VARUNASTRA/releases/download/v1.0/"
BUCKET = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/"
DATA = ROOT / "data" / "sen1floods11" / "v1.1"
# Which checkpoints to serve. Set VARUNASTRA_MODELS in the app's secrets/env to trim memory use.
RUNS = os.environ.get("VARUNASTRA_MODELS", "s1_unet_r34,s1s2_unet_r34_odrop").split(",")
CHIPS_PER_TEST_COUNTRY, BOLIVIA_CHIPS = 1, 3


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)  # atomic, so a half-written file is never used


for run in RUNS:
    fetch(f"{RELEASE}{run.strip()}.pt", ROOT / "runs" / run.strip() / "best.pt")

# Pick the chips with the most water per country, so every chip has something to map.
rows = list(csv.DictReader(open(ROOT / "reports/tables/per_chip_iou.csv", encoding="utf-8-sig")))
by_country = defaultdict(list)
for r in rows:
    by_country[(r["split"], r["country"])].append(r)
picked = {"test": [], "bolivia": []}
for (split, _), rs in sorted(by_country.items()):
    rs.sort(key=lambda r: -int(r["water_px"]))
    picked[split] += [r["chip"] for r in rs[: BOLIVIA_CHIPS if split == "bolivia" else CHIPS_PER_TEST_COUNTRY]]

for split, chips in picked.items():
    for chip in chips:
        for kind in ("S1Hand", "S2Hand", "LabelHand"):
            fetch(f"{BUCKET}{kind}/{chip}_{kind}.tif", DATA / "data/flood_events/HandLabeled" / kind / f"{chip}_{kind}.tif")
    split_csv = DATA / "splits/flood_handlabeled" / f"flood_{split}_data.csv"
    split_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(split_csv, "w", newline="") as f:
        csv.writer(f).writerows([f"{c}_S1Hand.tif", f"{c}_LabelHand.tif"] for c in chips)

runpy.run_path(str(ROOT / "app" / "streamlit_app.py"), run_name="__main__")
