"""Generate report figures and tables: 5 EDA figures + model evaluation figures.

    python scripts/make_report_figures.py            # -> reports/figures/*.png, reports/tables/*.csv

EDA (whole hand-labeled dataset, all splits):
  eda1_dataset_composition   chips per country and split
  eda2_class_balance         pixel class shares per split + per-chip water fraction
  eda3_feature_distributions S1 VV/VH and S2 spectra / NDWI for water vs land pixels
  eda4_correlation_heatmap   Pearson correlation between all input channels, indices and the label
  eda5_sample_gallery        example chips: S1 VV, S2 true colour, label

Evaluation (test + Bolivia, using the trained checkpoints in runs/):
  eval1_training_curves      train loss / val water IoU per epoch for every run
  eval2_confusion_matrices   per model and split
  eval3_model_comparison     water IoU / F1 / precision / recall
  eval4_pr_threshold         precision-recall curves and IoU vs decision threshold
  eval5_per_chip_iou         per-chip water IoU distribution
  eval6_per_country_iou      water IoU per country
  eval7_cloud_robustness     water IoU vs synthetic cloud cover (needs runs/*/cloud_check.json)
  eval8_qualitative          predictions and error maps on example chips
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.data import SPLIT_FILES, chip_path, list_chips  # noqa: E402
from src.io_utils import read_raster  # noqa: E402
from src.metrics import compute_metrics, confusion_matrix  # noqa: E402
from src.preprocess import IGNORE_INDEX, preprocess_label, preprocess_s1, preprocess_s2  # noqa: E402

ROOT = PROJECT / "data/sen1floods11/v1.1"
FIG = PROJECT / "reports/figures"
TAB = PROJECT / "reports/tables"
RNG = np.random.default_rng(0)

# ---------------- style (validated palette: blue, orange, aqua, yellow in this fixed order) -------------
TEXT, TEXT2, GRID = "#191919", "#666666", "#ececec"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
LAND, WATER = "#d4d4d4", BLUE
SPLITS = ["train", "valid", "test", "bolivia"]
SPLIT_LABEL = {"train": "Train", "valid": "Validation", "test": "Test", "bolivia": "Bolivia (held out)"}
SPLIT_COLOR = {"train": BLUE, "valid": ORANGE, "test": AQUA, "bolivia": YELLOW}
# Runs in fixed colour-slot order; colour follows the model in every figure.
RUNS = {
    "s1_unet_r34": ("Radar (S1)", BLUE),
    "s1s2_unet_r34": ("Radar + optical (S1+S2)", ORANGE),
    "s1s2_unet_r34_odrop": ("S1+S2 + optical dropout", AQUA),
    "s1_unet_r34_p100": ("Radar, 100 epochs", YELLOW),
}
EVAL_RUNS = ["s1_unet_r34", "s1s2_unet_r34", "s1s2_unet_r34_odrop"]  # re-run inference for these
S2_NAMES = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f9ff", "#9dc8f7", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f39a9a", "#c8292a"])

plt.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans", "text.color": TEXT,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "axes.titlesize": 11.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 200, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"  saved reports/figures/{name}.png", flush=True)


def write_csv(name, rows, header):
    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:  # BOM: Excel-friendly
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  saved reports/tables/{name}.csv", flush=True)


def country(chip_id):
    return chip_id.split("_")[0]


def suptitle(fig, title, sub=None):
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", y=1.0)
    if sub:
        fig.text(0.01, 0.955, sub, ha="left", va="top", color=TEXT2, fontsize=10)


def s2_rgb(s2_raw):
    rgb = np.nan_to_num(s2_raw[[3, 2, 1]].astype(np.float32) / 10000).transpose(1, 2, 0)
    return np.clip(rgb / max(np.percentile(rgb, 98), 1e-6), 0, 1)


def show_label(ax, y):
    ax.imshow(np.ma.masked_equal(y, IGNORE_INDEX), cmap=ListedColormap([LAND, WATER]), vmin=0, vmax=1,
              interpolation="nearest")


def iou(cm):
    return compute_metrics(cm)["water_iou"]


# =====================================================================================================
# Data pass: per-chip stats + a pixel sample for EDA
# =====================================================================================================
def load_dataset_stats(n_per_chip=1500):
    chips, samples = [], []
    for split in SPLITS:
        for cid in list_chips(ROOT, split):
            s1 = read_raster(chip_path(ROOT, cid, "S1Hand")).astype(np.float32)
            s2 = read_raster(chip_path(ROOT, cid, "S2Hand")).astype(np.float32)
            lab = read_raster(chip_path(ROOT, cid, "LabelHand"))[0]
            n = lab.size
            valid = (lab == 0) | (lab == 1)
            bright = (s2[1] > 2500) & (s2[2] > 2500) & (s2[3] > 2500)
            chips.append({
                "chip": cid, "split": split, "country": country(cid),
                "water_px": int((lab == 1).sum()), "land_px": int((lab == 0).sum()),
                "nodata_px": int((~valid).sum()), "n_px": n,
                "s1_nan_frac": float((~np.isfinite(s1)).any(0).mean()),
                "bright_frac": float(bright.mean()),
            })
            ok = np.flatnonzero(valid.ravel() & np.isfinite(s1).all(0).ravel())
            if len(ok):
                idx = RNG.choice(ok, size=min(n_per_chip, len(ok)), replace=False)
                samples.append(np.concatenate([s1.reshape(2, -1)[:, idx], s2.reshape(13, -1)[:, idx],
                                               lab.ravel()[idx][None].astype(np.float32)]))
    return chips, np.concatenate(samples, axis=1)  # samples: (16, N) = VV, VH, B1..B12, label


# =====================================================================================================
# EDA figures
# =====================================================================================================
def eda1_composition(chips):
    counts = defaultdict(Counter)
    for c in chips:
        counts[c["country"]][c["split"]] += 1
    countries = sorted(counts, key=lambda k: sum(counts[k].values()))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    left = np.zeros(len(countries))
    for s in SPLITS:
        vals = np.array([counts[k][s] for k in countries])
        ax.barh(countries, vals, left=left, color=SPLIT_COLOR[s], label=SPLIT_LABEL[s],
                height=0.62, edgecolor="white", linewidth=1.5)
        left += vals
    for i, tot in enumerate(left):
        ax.text(tot + 0.8, i, f"{int(tot)}", va="center", color=TEXT, fontsize=9)
    ax.set_xlabel("number of 512 × 512 chips")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower right", bbox_to_anchor=(1, 1.0))
    tot_split = Counter(c["split"] for c in chips)
    suptitle(fig, "EDA 1 · Dataset composition: chips per flood event (country) and split",
             f"{len(chips)} hand-labeled chips · " + " · ".join(f"{SPLIT_LABEL[s]} {tot_split[s]}" for s in SPLITS)
             + " · Bolivia is held out entirely")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "eda1_dataset_composition")
    write_csv("dataset_composition", [[k] + [counts[k][s] for s in SPLITS] + [sum(counts[k].values())]
                                      for k in sorted(counts)], ["country"] + SPLITS + ["total"])


def eda2_class_balance(chips):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
    rows = []
    for i, s in enumerate(SPLITS):
        cs = [c for c in chips if c["split"] == s]
        w, l, nd = (sum(c[k] for c in cs) for k in ("water_px", "land_px", "nodata_px"))
        tot = w + l + nd
        shares = [w / tot, l / tot, nd / tot]
        rows.append([s, w, l, nd, *[round(100 * x, 2) for x in shares], round(100 * w / (w + l), 2)])
        left = 0
        for share, col, name in zip(shares, [WATER, LAND, "#f2f2f2"], ["Water", "Not water", "No data"]):
            a1.barh(i, share * 100, left=left, color=col, height=0.6, edgecolor="white", linewidth=1.5,
                    label=name if i == 0 else None, hatch="///" if name == "No data" else None)
            if share > 0.05:
                a1.text(left + share * 50, i, f"{share * 100:.1f}%", ha="center", va="center", fontsize=9,
                        color="white" if col == WATER else TEXT)
            left += share * 100
    a1.set_yticks(range(len(SPLITS)), [SPLIT_LABEL[s] for s in SPLITS])
    a1.invert_yaxis()
    a1.set_xlim(0, 100)
    a1.set_xlabel("share of all pixels (%)")
    a1.grid(axis="y", visible=False)
    a1.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    a1.set_title("(a) Pixel class shares per split", pad=28)

    wf = np.array([c["water_px"] / max(c["water_px"] + c["land_px"], 1) for c in chips]) * 100
    a2.hist(wf, bins=np.arange(0, 102.5, 2.5), color=BLUE, edgecolor="white", linewidth=1)
    a2.axvline(np.median(wf), color=TEXT, lw=1.2, ls="--")
    a2.text(np.median(wf) + 1.5, a2.get_ylim()[1] * 0.92, f"median {np.median(wf):.1f}%", color=TEXT, fontsize=9)
    a2.set_xlabel("water share of labelled pixels in a chip (%)")
    a2.set_ylabel("number of chips")
    a2.set_title("(b) Per-chip water fraction (all 446 chips)", pad=28)
    allw = sum(c["water_px"] for c in chips) / sum(c["water_px"] + c["land_px"] for c in chips)
    suptitle(fig, "EDA 2 · Class balance: water is the minority class",
             f"Water is {100 * allw:.1f}% of labelled pixels overall; most chips are under 20% water · "
             "motivates the class-weighted loss (water weight 3) + Dice")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "eda2_class_balance")
    write_csv("class_balance", rows, ["split", "water_px", "not_water_px", "nodata_px", "water_pct",
                                      "not_water_pct", "nodata_pct", "water_pct_of_labelled"])


def eda3_distributions(S):
    lab = S[15]
    w, l = lab == 1, lab == 0
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    for ax, b, name, rng in [(axes[0, 0], 0, "VV", (-35, 5)), (axes[0, 1], 1, "VH", (-40, 0))]:
        bins = np.linspace(*rng, 81)
        for m, col, lbl in [(l, "#9a9a9a", "Not water"), (w, WATER, "Water")]:
            ax.hist(np.clip(S[b, m], *rng), bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=col)
            ax.hist(np.clip(S[b, m], *rng), bins=bins, density=True, histtype="step", lw=2, color=col, label=lbl)
            med = np.median(S[b, m])
            ax.axvline(med, color=col, lw=1, ls="--")
        ax.set_xlabel(f"Sentinel-1 {name} backscatter (dB)")
        ax.set_ylabel("density")
        ax.legend(loc="upper left")
        ax.set_title(f"({'a' if b == 0 else 'b'}) S1 {name}: water is dark (smooth surface reflects radar away)")
        ax.text(0.98, 0.95, f"median water {np.median(S[b, w]):.1f} dB\nmedian land {np.median(S[b, l]):.1f} dB",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=TEXT2)

    ax = axes[1, 0]
    x = np.arange(13)
    refl = S[2:15] / 10000
    for m, col, lbl, off in [(l, "#7a7a7a", "Not water", -0.06), (w, WATER, "Water", 0.06)]:
        q1, med, q3 = np.percentile(refl[:, m], [25, 50, 75], axis=1)
        ax.fill_between(x, q1, q3, color=col, alpha=0.18, lw=0)
        ax.plot(x, med, color=col, marker="o", ms=5, label=f"{lbl} (median, IQR band)")
    ax.set_xticks(x, S2_NAMES)
    ax.set_ylabel("top-of-atmosphere reflectance")
    ax.set_xlabel("Sentinel-2 band")
    ax.legend(loc="upper left")
    ax.set_title("(c) S2 spectra: water absorbs NIR and SWIR")

    ax = axes[1, 1]
    b3, b8 = S[4], S[9]
    ndwi = (b3 - b8) / np.maximum(b3 + b8, 1)
    bins = np.linspace(-1, 1, 81)
    for m, col, lbl in [(l, "#9a9a9a", "Not water"), (w, WATER, "Water")]:
        ax.hist(ndwi[m], bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=col)
        ax.hist(ndwi[m], bins=bins, density=True, histtype="step", lw=2, color=col, label=lbl)
    ax.axvline(0, color=TEXT, lw=1, ls=":")
    ax.text(-0.03, ax.get_ylim()[1] * 0.97, "NDWI = 0", color=TEXT2, fontsize=9, ha="right", va="top")
    ax.set_xlabel("NDWI = (B3 − B8) / (B3 + B8)")
    ax.set_ylabel("density")
    ax.legend(loc="upper left")
    ax.set_title("(d) NDWI separates water well under clear sky")
    suptitle(fig, "EDA 3 · Feature distributions for water vs non-water pixels",
             f"Random sample of {S.shape[1]:,} labelled pixels ({int(w.sum()):,} water) across all 446 chips · "
             "values outside the axis range are clipped into the end bins (spike at VH −40 dB = very calm water)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "eda3_feature_distributions")


def eda4_correlation(S):
    b = {n: S[2 + i] for i, n in enumerate(S2_NAMES)}
    eps = 1
    feats = {"VV": S[0], "VH": S[1], "VV−VH": S[0] - S[1], **b,
             "NDWI": (b["B3"] - b["B8"]) / np.maximum(b["B3"] + b["B8"], eps),
             "MNDWI": (b["B3"] - b["B11"]) / np.maximum(b["B3"] + b["B11"], eps),
             "Water label": S[15]}
    names = list(feats)
    corr = np.corrcoef(np.stack([feats[n] for n in names]))
    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(corr[i, j]) > 0.65 else TEXT)
    for k in (2.5, 15.5, 17.5):  # separate S1 | S2 | indices | label
        ax.axhline(k, color="white", lw=3)
        ax.axvline(k, color="white", lw=3)
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02)
    cb.set_label("Pearson correlation")
    cb.outline.set_visible(False)
    top = sorted(((abs(corr[-1, i]), names[i], corr[-1, i]) for i in range(len(names) - 1)), reverse=True)[:3]
    suptitle(fig, "EDA 4 · Correlation heatmap: input channels, spectral indices and the water label",
             "Strongest correlations with the label: " + ", ".join(f"{n} ({v:+.2f})" for _, n, v in top)
             + " · visible/NIR S2 bands are highly inter-correlated")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "eda4_correlation_heatmap")
    write_csv("correlation_matrix", [[n] + [round(v, 4) for v in corr[i]] for i, n in enumerate(names)],
              ["feature"] + names)


def eda5_gallery(chips):
    by_country = defaultdict(list)
    for c in chips:
        wf = c["water_px"] / max(c["water_px"] + c["land_px"], 1)
        if 0.12 < wf < 0.6 and c["nodata_px"] / c["n_px"] < 0.2:
            by_country[c["country"]].append((abs(wf - 0.3), c["chip"]))
    picks = [min(v)[1] for k, v in sorted(by_country.items())][:6]
    fig, axes = plt.subplots(3, len(picks), figsize=(3.0 * len(picks), 9.6))
    for j, cid in enumerate(picks):
        s1 = preprocess_s1(read_raster(chip_path(ROOT, cid, "S1Hand")))
        axes[0, j].imshow(s1[0], cmap="gray", vmin=0, vmax=1)
        axes[1, j].imshow(s2_rgb(read_raster(chip_path(ROOT, cid, "S2Hand"))))
        show_label(axes[2, j], preprocess_label(read_raster(chip_path(ROOT, cid, "LabelHand"))))
        axes[0, j].set_title(cid.replace("_", " "), fontsize=10)
    for i, name in enumerate(["S1 VV (radar)", "S2 true colour", "Hand label"]):
        axes[i, 0].set_ylabel(name, fontsize=11, color=TEXT)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.legend(handles=[Patch(color=WATER, label="Water"), Patch(color=LAND, label="Not water"),
                        Patch(facecolor="white", edgecolor="#bdbdbd", label="No data")],
               ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    suptitle(fig, "EDA 5 · Sample chips from different flood events",
             "Water is dark in radar · no-data (white) marks clouds or unlabelled areas · the Ghana chip is fully "
             "cloud-covered in S2 yet water is clearly visible in radar")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    save(fig, "eda5_sample_gallery")


# =====================================================================================================
# Evaluation
# =====================================================================================================
def run_inference():
    """Probabilities for EVAL_RUNS on test + bolivia, plus labels and S1/S2 for display."""
    import torch
    from src.data import load_chip
    from src.evaluate import load_checkpoint
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for r in EVAL_RUNS:
        m, cfg, _ = load_checkpoint(PROJECT / "runs" / r / "best.pt", dev)
        models[r] = (m, cfg["data"]["modality"])
    out = {"chips": [], "split": [], "y": [], "prob": {r: [] for r in EVAL_RUNS}}
    with torch.no_grad():
        for split in ["test", "bolivia"]:
            for cid in list_chips(ROOT, split):
                x, y = load_chip(ROOT, cid, "s1s2")
                for r, (m, mod) in models.items():
                    xi = x[:2] if mod == "s1" else x
                    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                        logits = m(torch.from_numpy(np.ascontiguousarray(xi))[None].to(dev))
                    out["prob"][r].append(logits.float().softmax(1)[0, 1].cpu().numpy().astype(np.float16))
                out["chips"].append(cid)
                out["split"].append(split)
                out["y"].append(y.astype(np.uint8))
    print(f"  inference done on {len(out['chips'])} chips", flush=True)
    return out


def eval1_curves():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))
    for r, (name, col) in RUNS.items():
        h = json.loads((PROJECT / "runs" / r / "history.json").read_text())
        ep = np.array([e["epoch"] for e in h])
        tl = np.array([e["train_loss"] for e in h])
        vi = np.array([e["val_water_iou"] for e in h])
        k = 5
        smooth = np.convolve(np.pad(vi, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
        a1.plot(ep, tl, color=col, label=name)
        a2.plot(ep, vi, color=col, lw=1, alpha=0.25)
        a2.plot(ep, smooth, color=col, label=name)
        b = int(np.argmax(vi))
        a2.plot(ep[b], vi[b], "o", ms=8, color=col, mec="white", mew=2, zorder=5)
        below = r == "s1s2_unet_r34_odrop"  # keep its label clear of the S1+S2 label just above
        a2.annotate(f"{vi[b]:.3f}", (ep[b], vi[b]), xytext=(4, -14 if below else 6), textcoords="offset points",
                    fontsize=8.5, color=TEXT)
    a1.set_xlabel("epoch"), a1.set_ylabel("training loss (weighted CE + Dice)")
    a1.set_title("(a) Training loss")
    a1.legend()
    a2.set_xlabel("epoch"), a2.set_ylabel("validation water IoU")
    a2.set_ylim(0.3, 0.9)
    a2.set_title("(b) Validation water IoU (5-epoch mean; faint = raw; dot = best checkpoint)")
    a2.legend(loc="lower right")
    suptitle(fig, "Evaluation 1 · Training curves",
             "Early stopping (patience 20) ends runs 20 epochs after the best validation IoU · "
             "'Radar, 100 epochs' has early stopping disabled")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "eval1_training_curves")


def eval2_confusion(P):
    fig, axes = plt.subplots(2, len(EVAL_RUNS), figsize=(4.6 * len(EVAL_RUNS), 8.8))
    rows = []
    for i, split in enumerate(["test", "bolivia"]):
        sel = [k for k, s in enumerate(P["split"]) if s == split]
        y = np.concatenate([P["y"][k].ravel() for k in sel])
        for j, r in enumerate(EVAL_RUNS):
            p = np.concatenate([P["prob"][r][k].ravel() for k in sel]) >= 0.5
            cm = confusion_matrix(p, y)
            norm = cm / cm.sum(1, keepdims=True)
            ax = axes[i, j]
            ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
            ax.grid(False)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{100 * norm[a, b]:.1f}%\n({cm[a, b] / 1e6:.2f} M px)", ha="center",
                            va="center", fontsize=10, color="white" if norm[a, b] > 0.55 else TEXT)
            ax.set_xticks([0, 1], ["Not water", "Water"])
            ax.set_yticks([0, 1], ["Not water", "Water"])
            ax.set_xlabel("predicted")
            if j == 0:
                ax.set_ylabel(f"{SPLIT_LABEL[split]}\n\ntrue")
            m = compute_metrics(cm)
            ax.set_title(f"{RUNS[r][0]}\nwater IoU {m['water_iou']:.3f} · F1 {m['water_f1']:.3f}", fontsize=10)
            for s in ax.spines.values():
                s.set_visible(False)
            rows.append([split, r, *cm.ravel().tolist(), *[round(m[k], 4) for k in
                                                            ("water_iou", "water_f1", "precision", "recall",
                                                             "miou", "accuracy")]])
    suptitle(fig, "Evaluation 2 · Confusion matrices (row-normalised; pixel counts in brackets)",
             "Rows = true class, columns = predicted class · no-data pixels excluded · threshold 0.5")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "eval2_confusion_matrices")
    write_csv("confusion_matrices", rows, ["split", "run", "TN", "FP", "FN", "TP", "water_iou", "water_f1",
                                           "precision", "recall", "miou", "accuracy"])


def eval3_comparison():
    metrics = [("water_iou", "Water IoU"), ("water_f1", "Water F1"), ("precision", "Precision"),
               ("recall", "Recall")]
    res = {r: json.loads((PROJECT / "runs" / r / "best_eval.json").read_text()) for r in RUNS}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    width = 0.2
    rows = []
    for ax, split in zip(axes, ["test", "bolivia"]):
        for i, (r, (name, col)) in enumerate(RUNS.items()):
            vals = [res[r][split][k] for k, _ in metrics]
            xs = np.arange(len(metrics)) + (i - 1.5) * width
            ax.bar(xs, vals, width=width * 0.92, color=col, label=name, edgecolor="white", linewidth=1)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
            rows.append([split, r] + [round(v, 4) for v in vals])
        ax.set_xticks(range(len(metrics)), [m for _, m in metrics])
        ax.set_ylim(0.5, 1.0)
        ax.grid(axis="x", visible=False)
        ax.set_title(SPLIT_LABEL[split] + (" set" if split == "test" else ""))
    axes[0].set_ylabel("score (y-axis starts at 0.5)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper left", bbox_to_anchor=(0.01, 0.93))
    suptitle(fig, "Evaluation 3 · Model comparison on the test set and the held-out Bolivia split",
             "Pixel-level metrics for the water class, threshold 0.5, no-data excluded")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "eval3_model_comparison")
    write_csv("model_comparison", rows, ["split", "run"] + [k for k, _ in metrics])


def eval4_pr(P):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
    sel = [k for k, s in enumerate(P["split"]) if s == "test"]
    y = np.concatenate([P["y"][k].ravel() for k in sel])
    valid = y != IGNORE_INDEX
    yv = y[valid] == 1
    edges = np.linspace(0, 1, 1001)
    thr = edges[:-1]
    rows = []
    for r in EVAL_RUNS:
        name, col = RUNS[r]
        p = np.concatenate([P["prob"][r][k].ravel() for k in sel])[valid].astype(np.float32)
        hw, _ = np.histogram(p[yv], bins=edges)
        hl, _ = np.histogram(p[~yv], bins=edges)
        tp = np.cumsum(hw[::-1])[::-1]  # predicted water at threshold >= thr
        fp = np.cumsum(hl[::-1])[::-1]
        fn = yv.sum() - tp
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / yv.sum()
        ious = tp / np.maximum(tp + fp + fn, 1)
        # AP: walk thresholds from high to low (recall rising from 0), step-wise sum of precision x recall gain
        r_up = np.concatenate([[0.0], rec[::-1]])
        ap = float(np.sum(np.diff(r_up) * prec[::-1]))
        a1.plot(rec, prec, color=col, label=f"{name} (AP {ap:.3f})")
        k5 = 500
        a1.plot(rec[k5], prec[k5], "o", color=col, ms=8, mec="white", mew=2, zorder=5)
        a2.plot(thr, ious, color=col, label=name)
        kb = int(np.argmax(ious))
        a2.plot(thr[kb], ious[kb], "o", color=col, ms=8, mec="white", mew=2, zorder=5)
        off = {"s1s2_unet_r34": (-10, 8), "s1s2_unet_r34_odrop": (8, -16)}.get(r, (5, 8))
        a2.annotate(f"best {ious[kb]:.3f} @ {thr[kb]:.2f}", (thr[kb], ious[kb]), xytext=off,
                    textcoords="offset points", fontsize=8.5, color=TEXT, ha="right" if off[0] < 0 else "left")
        rows.append([r, round(ap, 4), round(float(ious[k5]), 4), round(float(thr[kb]), 3), round(float(ious[kb]), 4)])
    a1.set_xlabel("recall (water)"), a1.set_ylabel("precision (water)")
    a1.set_xlim(0, 1), a1.set_ylim(0, 1.02)
    a1.set_title("(a) Precision-recall curve (dot = threshold 0.5)")
    a1.legend(loc="lower left")
    a2.axvline(0.5, color=TEXT2, lw=1, ls=":")
    a2.set_xlabel("decision threshold on P(water)"), a2.set_ylabel("water IoU")
    a2.set_ylim(0.3, 0.9)
    a2.set_title("(b) Water IoU vs decision threshold")
    a2.legend(loc="lower center")
    suptitle(fig, "Evaluation 4 · Precision-recall and threshold analysis (test set, pixel level)",
             "AP = average precision · the default threshold 0.5 is close to optimal for every model")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "eval4_pr_threshold")
    write_csv("pr_threshold", rows, ["run", "average_precision", "iou_at_0.5", "best_threshold", "best_iou"])


def per_chip(P):
    rows = []
    for k, cid in enumerate(P["chips"]):
        y = P["y"][k]
        n_water = int((y == 1).sum())
        rec = {"chip": cid, "split": P["split"][k], "country": country(cid), "water_px": n_water}
        for r in EVAL_RUNS:
            cm = confusion_matrix(P["prob"][r][k] >= 0.5, y)
            rec[r] = iou(cm) if n_water >= 100 else np.nan
            rec[r + "_cm"] = cm
        rows.append(rec)
    return rows


def eval5_per_chip(rows):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [3, 1.6]}, sharey=True)
    for ax, split in zip(axes, ["test", "bolivia"]):
        data = [[r[m] for r in rows if r["split"] == split and not np.isnan(r[m])] for m in EVAL_RUNS]
        bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=False,
                        medianprops={"color": TEXT, "lw": 1.5}, whiskerprops={"color": "#9a9a9a"},
                        capprops={"color": "#9a9a9a"})
        for patch, m in zip(bp["boxes"], EVAL_RUNS):
            patch.set_facecolor(RUNS[m][1] + "40")
            patch.set_edgecolor(RUNS[m][1])
        for i, (d, m) in enumerate(zip(data, EVAL_RUNS)):
            jit = RNG.uniform(-0.15, 0.15, len(d))
            ax.scatter(np.full(len(d), i + 1) + jit, d, s=14, color=RUNS[m][1], alpha=0.75, lw=0, zorder=3)
            ax.text(i + 1, 1.04, f"median {np.median(d):.2f}", ha="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(range(1, len(EVAL_RUNS) + 1), [RUNS[m][0].replace(" + ", "\n+ ") for m in EVAL_RUNS],
                      fontsize=9)
        ax.set_ylim(-0.03, 1.1)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{SPLIT_LABEL[split]} · {len(data[0])} chips")
    axes[0].set_ylabel("per-chip water IoU")
    suptitle(fig, "Evaluation 5 · Per-chip water IoU distribution",
             "Each dot is one chip (chips with < 100 water pixels excluded: IoU undefined/unstable) · box = IQR")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "eval5_per_chip_iou")
    write_csv("per_chip_iou", [[r["chip"], r["split"], r["country"], r["water_px"]] +
                               [("" if np.isnan(r[m]) else round(r[m], 4)) for m in EVAL_RUNS] for r in rows],
              ["chip", "split", "country", "water_px"] + EVAL_RUNS)


def eval6_per_country(rows):
    countries = sorted({r["country"] for r in rows})
    res = {m: [] for m in EVAL_RUNS}
    out = []
    for c in countries:
        line = [c]
        for m in EVAL_RUNS:
            cm = sum(r[m + "_cm"] for r in rows if r["country"] == c)
            res[m].append(iou(cm))
            line.append(round(iou(cm), 4))
        out.append(line + [sum(1 for r in rows if r["country"] == c)])
    order = np.argsort(res["s1_unet_r34"])
    fig, ax = plt.subplots(figsize=(11, 6.4))
    h = 0.26
    for i, m in enumerate(EVAL_RUNS):
        ys = np.arange(len(countries)) + (i - 1) * h
        vals = np.array(res[m])[order]
        ax.barh(ys, vals, height=h * 0.9, color=RUNS[m][1], label=RUNS[m][0], edgecolor="white", linewidth=1)
        for yy, v in zip(ys, vals):
            ax.text(v + 0.006, yy, f"{v:.2f}", va="center", fontsize=7.5, color=TEXT)
    n = {c: sum(1 for r in rows if r["country"] == c) for c in countries}
    ax.set_yticks(range(len(countries)), [f"{countries[k]} ({n[countries[k]]})" for k in order])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("water IoU (pixels pooled per country)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
    suptitle(fig, "Evaluation 6 · Water IoU per flood event (test + Bolivia)",
             "Number of chips in brackets · sorted by the radar-only model")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "eval6_per_country_iou")
    write_csv("per_country_iou", out, ["country"] + EVAL_RUNS + ["n_chips"])


def eval7_cloud():
    files = {r: PROJECT / "runs" / r / "cloud_check.json" for r in ["s1s2_unet_r34", "s1s2_unet_r34_odrop"]}
    if not all(f.exists() for f in files.values()):
        print("  skip eval7: cloud_check.json missing", flush=True)
        return
    cc = {r: json.loads(f.read_text()) for r, f in files.items()}
    scen = ["clean", "cloud_25", "cloud_50", "cloud_75", "cloud_100"]
    xs = [0, 25, 50, 75, 100]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    rows = []
    for ax, split in zip(axes, ["test", "bolivia"]):
        s1v = cc["s1s2_unet_r34"][split]["s1_model"]["water_iou"]
        ax.plot([0, 100], [s1v, s1v], color=BLUE, label=RUNS["s1_unet_r34"][0] + " (ignores optical)")
        ax.plot(120, s1v, "o", color=BLUE, ms=8, mec="white", mew=2)
        rows.append([split, "s1_unet_r34"] + [round(s1v, 4)] * 6)
        for r in files:
            vals = [cc[r][split][s]["water_iou"] for s in scen]
            miss = cc[r][split]["missing"]["water_iou"]
            ax.plot(xs, vals, color=RUNS[r][1], marker="o", ms=7, mec="white", mew=1.5, label=RUNS[r][0])
            ax.plot(120, miss, "o", color=RUNS[r][1], ms=8, mec="white", mew=2)
            ax.annotate(f"{vals[-1]:.2f}", (100, vals[-1]), xytext=(-4, -14), textcoords="offset points",
                        fontsize=8.5, color=TEXT, ha="right")
            rows.append([split, r] + [round(v, 4) for v in vals] + [round(miss, 4)])
        ax.axvline(110, color=GRID, lw=1.5)
        ax.set_xticks(xs + [120], ["0%\n(clear)", "25%", "50%", "75%", "100%", "No S2\n(zeros)"])
        ax.set_xlim(-5, 127)
        ax.set_ylim(0, 0.9)
        ax.set_xlabel("synthetic cloud cover over the optical bands")
        ax.set_title(SPLIT_LABEL[split])
    axes[0].set_ylabel("water IoU")
    axes[0].legend(loc="lower left")
    suptitle(fig, "Evaluation 7 · Robustness to cloud cover (radar always intact)",
             "Clouds = smooth random patches filled with real cloud spectra from training chips · "
             "optical dropout prevents the collapse")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "eval7_cloud_robustness")
    write_csv("cloud_robustness", rows, ["split", "run"] + scen + ["missing"])


def eval8_qualitative(P, rows):
    cand = []
    for k, r in enumerate(rows):
        y = P["y"][k]
        nv = (y != IGNORE_INDEX).sum()
        wf = (y == 1).sum() / max(nv, 1)
        if 0.1 < wf < 0.6 and nv > 0.8 * y.size:
            cand.append((r["country"], k))
    seen, picks = set(), []
    for c, k in sorted(cand, key=lambda t: (P["split"][t[1]] != "bolivia", t[0])):
        if c not in seen:
            seen.add(c)
            picks.append(k)
    picks = picks[:5]
    show_runs = ["s1_unet_r34", "s1s2_unet_r34_odrop"]
    cols = ["S1 VV (radar)", "S2 true colour", "Hand label"] + [f"Errors: {RUNS[m][0]}" for m in show_runs]
    err_cmap = ListedColormap(["#efefef", BLUE, ORANGE, AQUA])  # TN, TP, FP, FN
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(3.0 * len(cols), 3.1 * len(picks)))
    for i, k in enumerate(picks):
        cid = P["chips"][k]
        y = P["y"][k].astype(np.int64)
        axes[i, 0].imshow(preprocess_s1(read_raster(chip_path(ROOT, cid, "S1Hand")))[0], cmap="gray", vmin=0, vmax=1)
        axes[i, 1].imshow(s2_rgb(read_raster(chip_path(ROOT, cid, "S2Hand"))))
        show_label(axes[i, 2], y)
        axes[i, 0].set_ylabel(cid.replace("_", " "), fontsize=10, color=TEXT)
        for j, m in enumerate(show_runs):
            p = (P["prob"][m][k] >= 0.5).astype(np.int64)
            e = np.select([(y == 0) & (p == 0), (y == 1) & (p == 1), (y == 0) & (p == 1), (y == 1) & (p == 0)],
                          [0, 1, 2, 3], 0)
            axes[i, 3 + j].imshow(np.ma.masked_where(y == IGNORE_INDEX, e), cmap=err_cmap, vmin=-0.5, vmax=3.5,
                                  interpolation="nearest")
            axes[i, 3 + j].text(0.02, 0.98, f"IoU {rows[k][m]:.2f}", transform=axes[i, 3 + j].transAxes,
                                va="top", fontsize=9, color=TEXT, bbox={"fc": "white", "ec": "none", "alpha": 0.85,
                                                                       "pad": 2})
    for j, c in enumerate(cols):
        axes[0, j].set_title(c, fontsize=10)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.legend(handles=[Patch(color=WATER, label="Water (label) / correct water (TP)"),
                        Patch(color=LAND, label="Not water (label)"),
                        Patch(color="#efefef", label="Correct not-water (TN)"),
                        Patch(color=ORANGE, label="False alarm (FP)"), Patch(color=AQUA, label="Missed water (FN)"),
                        Patch(facecolor="white", edgecolor="#bdbdbd", label="No data")],
               ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.005), fontsize=9)
    suptitle(fig, "Evaluation 8 · Example predictions and error maps (threshold 0.5)",
             "Test chips from different flood events (10-60% water, mostly labelled) · IoU per chip in the corner")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "eval8_qualitative")


def main():
    print("[1/3] reading dataset for EDA ...", flush=True)
    chips, S = load_dataset_stats()
    write_csv("chip_stats", [[c[k] for k in c] for c in chips], list(chips[0]))
    eda1_composition(chips)
    eda2_class_balance(chips)
    eda3_distributions(S)
    eda4_correlation(S)
    eda5_gallery(chips)
    print("[2/3] running models on test + Bolivia ...", flush=True)
    P = run_inference()
    rows = per_chip(P)
    print("[3/3] evaluation figures ...", flush=True)
    eval1_curves()
    eval2_confusion(P)
    eval3_comparison()
    eval4_pr(P)
    eval5_per_chip(rows)
    eval6_per_country(rows)
    eval7_cloud()
    eval8_qualitative(P, rows)
    print(f"done -> {FIG}")


if __name__ == "__main__":
    main()
