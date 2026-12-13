"""Side-by-side figure for a predicted scene: S1 VV, S2 true colour, both flood maps and their agreement.

    python scripts/plot_scene_maps.py --input scene.tif --maps map_s1.tif map_s1s2.tif \
        --labels "Radar (S1)" "S1+S2 + optical dropout" --title "Koshi, Nepal" --out figure.png

The input is a 15-band export (scripts/export_s1_gee.py --with_s2); map files are src.predict outputs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocess import preprocess_s1  # noqa: E402

TEXT, TEXT2 = "#191919", "#666666"
BLUE, ORANGE, AQUA, LAND, CLOUD = "#257de0", "#f47230", "#00b894", "#d4d4d4", "#9a9a9a"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--maps", nargs=2, required=True, type=Path)
    p.add_argument("--labels", nargs=2, default=["Model A", "Model B"])
    p.add_argument("--title", default="Flood maps")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)

    with rasterio.open(a.input) as src:
        img = src.read().astype(np.float32)
        px_km2 = abs(src.transform.a * src.transform.e) / 1e6
    s1 = np.where(img[:2] == -9999, np.nan, img[:2])
    nodata = ~np.isfinite(s1).all(0)
    s2 = img[2:]
    s2_missing = (np.nan_to_num(s2) == 0).all(0) & ~nodata  # cloud-masked / no clear optical
    m1, m2 = (rasterio.open(m).read(1) for m in a.maps)

    fig, axes = plt.subplots(2, 3, figsize=(16, 11.5))
    ax = axes.ravel()
    ax[0].imshow(preprocess_s1(np.nan_to_num(s1, nan=-30.0))[0], cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("Sentinel-1 VV (radar)")

    rgb = np.nan_to_num(s2[[3, 2, 1]] / 10000).transpose(1, 2, 0)
    valid = ~s2_missing & ~nodata
    rgb = np.clip(rgb / max(np.percentile(rgb[valid], 98), 1e-6), 0, 1) if valid.any() else rgb
    rgb[s2_missing] = matplotlib.colors.to_rgb(CLOUD)
    ax[1].imshow(rgb)
    ax[1].set_title(f"Sentinel-2 true colour (grey = cloud-masked, {100 * s2_missing.mean():.0f}%)")

    cmap = ListedColormap([LAND, BLUE])
    for k, (m, lbl) in enumerate(zip((m1, m2), a.labels)):
        ax[2 + k].imshow(np.ma.masked_equal(m, 255), cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax[2 + k].set_title(f"{lbl}: {(m == 1).sum() * px_km2:.1f} km² water")

    both = (m1 == 1) & (m2 == 1)
    only1 = (m1 == 1) & (m2 == 0)
    only2 = (m1 == 0) & (m2 == 1)
    agree = np.select([both, only1, only2], [1, 2, 3], 0).astype(float)
    agree[nodata] = np.nan
    ax[4].imshow(np.ma.masked_invalid(agree), cmap=ListedColormap(["#efefef", BLUE, ORANGE, AQUA]),
                 vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax[4].set_title("Agreement between the two maps")

    # agreement stats in clear vs cloud-masked areas
    rows = []
    for name, region in [("clear S2", valid), ("cloud-masked S2", s2_missing)]:
        w = (m1 == 1) | (m2 == 1)
        r = region & w
        iou = (both & region).sum() / max(r.sum(), 1)
        rows.append((name, (m1[region] == 1).sum() * px_km2, (m2[region] == 1).sum() * px_km2, iou))
    ax[5].axis("off")
    txt = "Water area by region\n\n" + f"{'':18}{a.labels[0][:12]:>13}{a.labels[1][:12]:>14}{'map IoU':>10}\n"
    for name, x1, x2, iou in rows:
        txt += f"{name:18}{x1:10.1f} km²{x2:10.1f} km²{iou:10.2f}\n"
    ax[5].text(0.0, 0.95, txt, va="top", family="monospace", fontsize=10.5, color=TEXT)
    ax[5].legend(handles=[Patch(color=BLUE, label="Water"), Patch(color=LAND, label="Not water"),
                          Patch(color=BLUE, label="Agreement: both water"),
                          Patch(color=ORANGE, label=f"Water only in {a.labels[0]}"),
                          Patch(color=AQUA, label=f"Water only in {a.labels[1]}"),
                          Patch(color="#efefef", label="Agreement: both not water")],
                 loc="lower left", frameon=False, fontsize=10)
    for x in ax[:5]:
        x.set_xticks([]), x.set_yticks([])
        title = x.get_title()  # move the centred title to the left (and clear the centred one)
        x.set_title("")
        x.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
        for s in x.spines.values():
            s.set_visible(False)
    fig.suptitle(a.title, x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"saved {a.out}")
    for name, x1, x2, iou in rows:
        print(f"{name:16} {a.labels[0]}: {x1:.1f} km2 | {a.labels[1]}: {x2:.1f} km2 | agreement IoU {iou:.2f}")


if __name__ == "__main__":
    main()
