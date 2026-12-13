"""Interactive demo of the flood-mapping models.

    streamlit run app/streamlit_app.py

Tabs:
  1. Benchmark chips - pick a Sen1Floods11 test/Bolivia chip, compare models against the hand label,
     and cover the optical bands with clouds to see which models still work.
  2. Your own scene  - run a model on a GeoTIFF (scripts/export_s1_gee.py output) and download the map.
  3. Results         - headline metrics of every trained run and the main report figures.
"""
from __future__ import annotations

import io
import json
import os
import zlib
import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.data import _CLOUD_SHAPE, _smooth_field, chip_path, list_chips, load_chip  # noqa: E402
from src.evaluate import load_checkpoint  # noqa: E402
from src.io_utils import read_raster  # noqa: E402
from src.metrics import compute_metrics, confusion_matrix  # noqa: E402
from src.predict import N_S1, NODATA_OUT, select_and_preprocess, sliding_window_prob  # noqa: E402

DATA_ROOT = ROOT / "data" / "sen1floods11" / "v1.1"
SCENES_DIR = Path(os.environ.get("FLOOD_SCENES", ROOT.parent / "scenes"))

# Model registry: label -> (run dir, short description). Only runs with a best.pt are offered.
MODELS = {
    "Radar only (S1)": ("runs/s1_unet_r34", "Sentinel-1 VV/VH. Works in any weather."),
    "Radar + optical, cloud-robust (S1+S2 dropout)": (
        "runs/s1s2_unet_r34_odrop", "S1 + 13 S2 bands, trained with optical dropout. Best all-rounder."),
    "Radar + optical (S1+S2, plain)": (
        "runs/s1s2_unet_r34", "Best on clear sky, but fails under clouds. Kept for comparison."),
}
MODELS = {k: v for k, v in MODELS.items() if (ROOT / v[0] / "best.pt").exists()}

# Colours (shared with the report figures)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
LAND, NODATA, CLOUD = "#e9e9e9", "#8c8c8c", "#bdbdbd"


def rgb(hex_: str) -> np.ndarray:
    return np.array([int(hex_[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


# ---------------------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading model...")
def get_model(label: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, ckpt = load_checkpoint(ROOT / MODELS[label][0] / "best.pt", device)
    return model, cfg, device


def modality_of(label: str) -> str:
    return get_model(label)[1]["data"]["modality"]


def run_model(label: str, x: np.ndarray) -> np.ndarray:
    """x: preprocessed input in the model's own modality. Returns P(water) (H,W)."""
    model, cfg, device = get_model(label)
    return sliding_window_prob(model, np.ascontiguousarray(x), device, amp=cfg["train"].get("amp", True))


def run_on_s1s2(label: str, x15: np.ndarray) -> np.ndarray:
    """Run any model on a preprocessed 15-channel s1s2 input, taking the channels it needs."""
    mod = modality_of(label)
    return run_model(label, x15[:N_S1] if mod == "s1" else x15[N_S1:] if mod == "s2" else x15)


def s1_gray(s1_db: np.ndarray) -> np.ndarray:
    vv = np.nan_to_num(s1_db[0], nan=-30.0)
    g = np.clip((vv + 25) / 25, 0, 1)  # -25..0 dB
    return (np.stack([g] * 3, -1) * 255).astype(np.uint8)


def s2_rgb(s2_raw: np.ndarray, missing: np.ndarray | None = None) -> np.ndarray:
    """True colour from raw S2 (13 bands, x10000), percentile stretch; missing pixels grey."""
    img = np.nan_to_num(s2_raw[[3, 2, 1]] / 10000).transpose(1, 2, 0).astype(np.float32)
    ok = (img > 0).any(-1) if missing is None else ~missing
    hi = np.percentile(img[ok], 98) if ok.any() else 1.0
    out = (np.clip(img / max(hi, 1e-6), 0, 1) * 255).astype(np.uint8)
    if missing is not None:
        out[missing] = rgb(CLOUD)
    return out


def s2_rgb_from_input(x: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """True colour of a preprocessed (possibly cloud-covered) input, stretched like the clean chip."""
    bands = [N_S1 + 3, N_S1 + 2, N_S1 + 1]  # B4, B3, B2
    img = x[bands].transpose(1, 2, 0)
    ref = clean[bands]
    hi = np.percentile(ref[:, (ref > 0).any(0)], 98) if (ref > 0).any() else 1.0
    out = (np.clip(img / max(hi, 1e-6), 0, 1) * 255).astype(np.uint8)
    out[(img == 0).all(-1)] = rgb(CLOUD)
    return out


def mask_img(mask: np.ndarray) -> np.ndarray:
    out = np.empty(mask.shape + (3,), np.uint8)
    out[:] = rgb(LAND)
    out[mask == 1] = rgb(BLUE)
    out[mask == NODATA_OUT] = rgb(NODATA)
    return out


def error_img(pred: np.ndarray, label: np.ndarray) -> np.ndarray:
    out = np.empty(pred.shape + (3,), np.uint8)
    out[:] = rgb(LAND)
    out[(pred == 1) & (label == 1)] = rgb(BLUE)    # hit
    out[(pred == 1) & (label == 0)] = rgb(ORANGE)  # false alarm
    out[(pred == 0) & (label == 1)] = rgb(YELLOW)  # missed water
    out[label == 255] = rgb(NODATA)
    return out


def overlay(base: np.ndarray, mask: np.ndarray, alpha=0.6) -> np.ndarray:
    out = base.astype(np.float32).copy()
    w = mask == 1
    out[w] = (1 - alpha) * out[w] + alpha * rgb(BLUE)
    return out.astype(np.uint8)


def add_clouds(x15: np.ndarray, cover: float, kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cover `cover` of the chip's optical bands. Returns (new input, covered mask)."""
    x = x15.copy()
    h, w = x.shape[1:]
    if cover <= 0:
        return x, np.zeros((h, w), bool)
    rng = np.random.default_rng(seed)
    field = _smooth_field(h, w, rng)
    m = field >= np.quantile(field, 1 - cover) if cover < 1 else np.ones((h, w), bool)
    if kind.startswith("Masked"):
        x[N_S1:, m] = 0.0  # "no optical data", what export_s1_gee.py writes for masked clouds
    else:
        bright = 0.5 * (0.8 + 0.4 * _smooth_field(h, w, rng, grid=16))
        cloud = np.clip(_CLOUD_SHAPE[:, None, None] * bright[None], 0, 1)
        x[N_S1:, m] = cloud[:, m]
    return x, m


@st.cache_data
def chip_water_px() -> dict:
    """Water pixels per test/Bolivia chip, from the report tables (empty if not generated)."""
    f = ROOT / "reports" / "tables" / "per_chip_iou.csv"
    if not f.exists():
        return {}
    import csv
    with open(f, encoding="utf-8-sig") as fh:
        return {r["chip"]: int(r["water_px"]) for r in csv.DictReader(fh)}


SHORT = {"Radar only (S1)": "Radar only",
         "Radar + optical, cloud-robust (S1+S2 dropout)": "S1+S2 dropout",
         "Radar + optical (S1+S2, plain)": "S1+S2 plain"}
MODEL_COLOR = {"Radar only (S1)": BLUE, "Radar + optical, cloud-robust (S1+S2 dropout)": AQUA,
               "Radar + optical (S1+S2, plain)": ORANGE}
TRUTH_COLOR = "#6b6b6b"
CONF_HI, CONF_LO = 0.8, 0.2  # "confident water" >= 0.8; "uncertain" in (0.2, 0.8)


def short(lbl: str) -> str:
    return SHORT.get(lbl, lbl)


def prob_img(prob: np.ndarray, invalid: np.ndarray | None = None) -> np.ndarray:
    """Water probability as a single-hue ramp: light (0%) -> dark blue (100%)."""
    lo, hi = np.array([238, 243, 251], np.float32), np.array([21, 74, 154], np.float32)
    out = (lo + np.clip(prob, 0, 1)[..., None] * (hi - lo)).astype(np.uint8)
    if invalid is not None:
        out[invalid] = rgb(NODATA)
    return out


def conf_stats(prob: np.ndarray, valid: np.ndarray, thr: float = 0.5) -> dict:
    """Shares (% of valid pixels) of predicted, confident and uncertain water + mean confidence."""
    p = prob[valid]
    if p.size == 0:
        return {"water": 0.0, "confident": 0.0, "uncertain": 0.0, "certainty": 0.0}
    return {"water": 100 * (p >= thr).mean(), "confident": 100 * (p >= CONF_HI).mean(),
            "uncertain": 100 * ((p > CONF_LO) & (p < CONF_HI)).mean(),
            "certainty": 100 * np.maximum(p, 1 - p).mean()}


def bars(rows, title: str | None = None):
    """Horizontal bars on a 0-100% scale. rows: (name, pct, colour, right-hand text)."""
    html = f"<div style='font-weight:600;margin-bottom:6px'>{title}</div>" if title else ""
    for name, pct, color, txt in rows:
        html += (
            "<div style='display:flex;align-items:center;gap:10px;margin:5px 0;font-size:0.92rem'>"
            f"<div style='width:150px;flex:none'>{name}</div>"
            "<div style='flex:1;background:rgba(128,128,128,0.15);border-radius:4px;height:16px'>"
            f"<div style='width:{max(min(pct, 100), 0.4):.2f}%;background:{color};height:16px;"
            "border-radius:0 4px 4px 0'></div></div>"
            f"<div style='width:190px;flex:none;text-align:right'>{txt}</div></div>")
    st.markdown(html, unsafe_allow_html=True)


@st.cache_data(max_entries=256, show_spinner=False)
def chip_prob(lbl: str, chip: str, cover: float, kind: str) -> np.ndarray:
    """P(water) of a model on a benchmark chip with `cover` synthetic clouds (cached)."""
    x15, _ = load_chip(DATA_ROOT, chip, "s1s2")
    xin, _ = add_clouds(x15, cover, kind, seed=zlib.crc32(chip.encode()))
    return run_on_s1s2(lbl, xin)


def legend(items):
    html = " &nbsp; ".join(
        f'<span style="display:inline-block;width:12px;height:12px;background:{c};'
        f'border:1px solid #999;vertical-align:middle"></span> {t}' for c, t in items)
    st.markdown(f"<div style='font-size:0.9rem'>{html}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------- page
st.set_page_config(page_title="Flood mapping from satellites", page_icon="🌊", layout="wide")
st.title("Flood mapping from Sentinel-1 radar and Sentinel-2 optical imagery")
st.caption("U-Net (ResNet-34) trained on the Sen1Floods11 hand-labelled dataset. "
           f"Running on {'GPU: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}.")

if not MODELS:
    st.error("No trained checkpoints found under runs/. Train a model first (python -m src.train).")
    st.stop()

tab_chips, tab_scene, tab_results = st.tabs(["Benchmark chips", "Your own scene", "Results"])

# ---------------------------------------------------------------------------------------- tab 1
with tab_chips:
    if not (DATA_ROOT / "splits").exists():
        st.info("Sen1Floods11 is not downloaded. Run python scripts/download_sen1floods11.py.")
    else:
        st.markdown("Pick a held-out chip (never seen in training), compare the models with the "
                    "hand-drawn label, then add clouds to the optical image.")
        c1, c2, c3 = st.columns([1, 1, 2])
        split = c1.selectbox("Split", ["test", "bolivia"],
                             format_func=lambda s: {"test": "Test (11 countries)",
                                                    "bolivia": "Bolivia (unseen country)"}[s])
        chips = list_chips(DATA_ROOT, split)
        water = chip_water_px()  # sort each country's chips by amount of water, most first
        chips = sorted(chips, key=lambda c: -water.get(c, 0))
        countries = sorted({c.split("_")[0] for c in chips})
        country = c2.selectbox("Country", countries,
                               index=countries.index("Mekong") if "Mekong" in countries else 0)
        chip = c3.selectbox("Chip", [c for c in chips if c.startswith(country + "_")],
                            format_func=lambda c: f"{c}  ({100 * water[c] / 512**2:.0f}% water)" if c in water else c)
        chosen = st.multiselect("Models", list(MODELS), default=list(MODELS))

        c4, c5 = st.columns([2, 1])
        cover = c4.slider("Cloud cover over the optical image (%)", 0, 100, 0, 5) / 100
        kind = c5.radio("Cloud type", ["Real-looking clouds", "Masked (no optical data)"],
                        help="Real-looking: bright cloud spectra, like an un-masked cloudy image. "
                             "Masked: optical bands set to 0, like the cloud-masked export.")

        x15, label = load_chip(DATA_ROOT, chip, "s1s2")
        s1_raw = read_raster(chip_path(DATA_ROOT, chip, "S1Hand"))
        xin, cmask = add_clouds(x15, cover, kind, seed=zlib.crc32(chip.encode()))

        cols = st.columns(3)
        cols[0].image(s1_gray(s1_raw), caption="Sentinel-1 VV radar (water = dark)", width="stretch")
        cols[1].image(s2_rgb_from_input(xin, x15),
                      caption="Sentinel-2 true colour" + (f" ({cover:.0%} clouds)" if cover else ""),
                      width="stretch")
        cols[2].image(mask_img(label.astype(np.uint8)), caption="Hand label (truth)", width="stretch")

        if chosen:
            valid = label != 255
            px = 1e-4  # km² per 10 m pixel
            n_valid, n_true = int(valid.sum()), int((label == 1).sum())
            truth_pct = 100 * n_true / max(n_valid, 1)
            res = {}
            with st.spinner("Running models..."):
                for lbl in chosen:
                    prob = chip_prob(lbl, chip, cover, kind)
                    pred = (prob >= 0.5).astype(np.uint8)
                    m = compute_metrics(confusion_matrix(pred, label))
                    m0 = m if cover == 0 else compute_metrics(confusion_matrix(
                        (chip_prob(lbl, chip, 0.0, kind) >= 0.5).astype(np.uint8), label))
                    res[lbl] = {"prob": prob, "pred": pred, "m": m, "m0": m0, "c": conf_stats(prob, valid),
                                "fa_km2": ((pred == 1) & (label == 0)).sum() * px,
                                "miss_km2": ((pred == 0) & (label == 1)).sum() * px}
            scored = n_true >= 100

            st.subheader("Flood insights for this chip")
            k = st.columns(4)
            k[0].metric("Flooded share (hand label)", f"{truth_pct:.1f}%",
                        help="Water pixels as a share of the labelled area of the chip")
            k[1].metric("Flooded area (hand label)", f"{n_true * px:.2f} km²",
                        help=f"Chip: {512 * 512 * px:.1f} km², of which {n_valid * px:.1f} km² labelled")
            if scored:
                best = max(res, key=lambda l: res[l]["m"]["water_iou"])
                k[2].metric("Most accurate model", short(best))
                k[2].caption(f"water IoU {res[best]['m']['water_iou']:.2f} vs the hand label")
            else:
                k[2].metric("Most accurate model", "n/a", help="Fewer than 100 water pixels in the label")
            k[3].metric("Cloud cover on optical", f"{cover:.0%}",
                        help=kind if cover else "Clear sky: the optical image is untouched")

            left, right = st.columns([3, 2], gap="large")
            with left:
                rows = [("Hand label (truth)", truth_pct, TRUTH_COLOR, f"{truth_pct:.1f}% · {n_true * px:.2f} km²")]
                rows += [(short(l), r["c"]["water"], MODEL_COLOR.get(l, BLUE),
                          f"{r['c']['water']:.1f}% · {(r['pred'] == 1)[valid].sum() * px:.2f} km²")
                         for l, r in res.items()]
                bars(rows, "Predicted flood: share of the labelled area that is water")
                rows = [(short(l), r["c"]["certainty"], MODEL_COLOR.get(l, BLUE),
                         f"{r['c']['certainty']:.1f}% sure · {r['c']['uncertain']:.1f}% unsure")
                        for l, r in res.items()]
                bars(rows, "Model confidence: average certainty per pixel")
                st.caption(f"Certainty = how far each pixel's probability is from a coin flip "
                           f"(100% = always 0% or 100% sure). Unsure = water probability between "
                           f"{CONF_LO:.0%} and {CONF_HI:.0%}.")
            with right:
                st.markdown("**What this shows**")
                notes = []
                for l, r in res.items():
                    m, c = r["m"], r["c"]
                    diff = c["water"] - truth_pct
                    est = ("about right" if abs(diff) < 0.1 * max(truth_pct, 1) + 0.5
                           else f"{'over' if diff > 0 else 'under'}estimates by {abs(diff):.1f} points")
                    t = f"**{short(l)}** maps **{c['water']:.1f}%** of the chip as water ({est})."
                    if scored:
                        t += (f" It finds **{100 * m['recall']:.0f}%** of the real flood water; "
                              f"{100 * (1 - m['precision']):.0f}% of what it calls water is wrong "
                              f"({r['fa_km2']:.2f} km² false alarms).")
                    if cover > 0 and scored:
                        d = m["water_iou"] - r["m0"]["water_iou"]
                        t += (f" Clouds {'cut' if d < -0.02 else 'barely change'} its IoU "
                              f"({r['m0']['water_iou']:.2f} → {m['water_iou']:.2f}).")
                    notes.append(t)
                if scored and cover > 0 and len(res) > 1:
                    worst = min(res, key=lambda l: res[l]["m"]["water_iou"] - res[l]["m0"]["water_iou"])
                    drop = res[worst]["m0"]["water_iou"] - res[worst]["m"]["water_iou"]
                    if drop > 0.05:
                        notes.append(f"Under {cover:.0%} cloud, **{short(worst)}** loses the most "
                                     f"({drop:.2f} IoU): it relies on the optical bands that the clouds hide.")
                if (~valid).mean() > 0.2:
                    notes.append(f"{100 * (~valid).mean():.0f}% of this chip has no label (often cloud "
                                 "in the original image), so it is left out of every number here.")
                st.markdown("\n".join(f"- {t}" for t in notes))

            st.subheader("Maps")
            view = st.radio("Show", ["Errors vs the hand label", "Water probability (%)"], horizontal=True,
                            label_visibility="collapsed")
            if view.startswith("Errors"):
                legend([(BLUE, "Water correctly found"), (ORANGE, "False alarm"),
                        (YELLOW, "Missed water"), (LAND, "Land"), (NODATA, "No label")])
            else:
                legend([("#eef3fb", "0% (certainly land)"), ("#829fca", "50%"),
                        ("#154a9a", "100% (certainly water)"), (NODATA, "No label")])
            cols = st.columns(len(res))
            for col, (lbl, r) in zip(cols, res.items()):
                img_ = (error_img(r["pred"], label) if view.startswith("Errors")
                        else prob_img(r["prob"], ~valid))
                col.image(img_, width="stretch")
                col.markdown(f"**{lbl}**")
                if scored:
                    col.metric("Water IoU", f"{r['m']['water_iou']:.2f}",
                               None if cover == 0 else f"{r['m']['water_iou'] - r['m0']['water_iou']:+.2f} vs clear sky")
                col.caption(f"water {r['c']['water']:.1f}% · confident water {r['c']['confident']:.1f}% · "
                            f"precision {r['m']['precision']:.2f} · recall {r['m']['recall']:.2f}")
            st.caption("Tip: slide clouds to 60%+ with 'Real-looking clouds'. The plain S1+S2 model "
                       "breaks; the radar-only and the dropout model keep working.")

# ---------------------------------------------------------------------------------------- tab 2
with tab_scene:
    st.markdown("Run a model on a full GeoTIFF scene: 2 bands (VV, VH in dB) or 15 bands "
                "(VV, VH + 13 S2 L1C bands), e.g. from `scripts/export_s1_gee.py`.")
    local = sorted(p for p in SCENES_DIR.glob("*.tif") if "_flood_" not in p.name) if SCENES_DIR.exists() else []
    src_choice = st.radio("Scene", ["Upload a GeoTIFF"] + [p.name for p in local], horizontal=True,
                          index=1 if local else 0)
    up = st.file_uploader("GeoTIFF", type=["tif", "tiff"]) if src_choice == "Upload a GeoTIFF" else None
    path = None if up else (SCENES_DIR / src_choice if src_choice != "Upload a GeoTIFF" else None)

    if up or path:
        from rasterio.io import MemoryFile

        data = up.getvalue() if up else path.read_bytes()
        with MemoryFile(data) as mem, mem.open() as src:
            img = src.read().astype(np.float32)
            profile_crs, transform, src_nodata = src.crs, src.transform, src.nodata
        nb = img.shape[0]
        options = [k for k in MODELS if (nb >= 2 and modality_of(k) == "s1") or (nb == 15)]
        if not options:
            st.error(f"The file has {nb} bands; expected 2 or 15.")
        else:
            default = next((k for k in options if "dropout" in k), options[0]) if nb == 15 else options[0]
            lbl = st.selectbox("Model", options, index=options.index(default))
            thr = st.slider("Water probability threshold", 0.1, 0.9, 0.5, 0.05)

            bad = ~np.isfinite(img[:N_S1])
            if src_nodata is not None and np.isfinite(src_nodata):
                bad |= img[:N_S1] == src_nodata
            nodata = bad.all(0)
            s1_db = np.where(bad, np.nan, img[:N_S1])
            s2_missing = (np.nan_to_num(img[N_S1:]) == 0).all(0) & ~nodata if nb == 15 else None
            if nb == 15 and s2_missing.mean() > 0.5 and "dropout" in lbl:
                st.warning(f"{s2_missing.mean():.0%} of the optical image is cloud-masked; the radar-only "
                           "model may be as good here.")

            scene_id = (src_choice if path else up.name, len(data))
            cache = st.session_state.setdefault("scene_probs", {})
            if cache.get("_scene") != scene_id:
                cache.clear()
                cache["_scene"] = scene_id
            for l in options:  # every compatible model, so they can be compared
                if l not in cache:
                    with st.spinner(f"Running {short(l)} on {img.shape[2]}×{img.shape[1]} px..."):
                        cache[l] = run_model(l, select_and_preprocess(img, modality_of(l)))
            prob = cache[lbl]
            mask = (prob >= thr).astype(np.uint8)
            mask[nodata] = NODATA_OUT
            valid = ~nodata
            c = conf_stats(prob, valid, thr)

            px_km2 = abs(transform.a * transform.e) / 1e6 if profile_crs and profile_crs.is_projected else None
            area = (lambda n: f"{n * px_km2:.1f} km²") if px_km2 else (lambda n: f"{n:,} px")
            st.subheader("Flood insights for this scene")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Flooded share of the image", f"{c['water']:.1f}%",
                      help=f"Pixels with water probability ≥ {thr:.0%}, as a share of the valid scene")
            m2.metric("Water area", area(int((mask == 1).sum())),
                      help=f"Scene: {area(int(valid.sum()))} ({img.shape[2]}×{img.shape[1]} px)")
            m3.metric("Confident water", f"{c['confident']:.1f}%",
                      help=f"Share of the scene with water probability ≥ {CONF_HI:.0%}")
            m4.metric("Uncertain pixels", f"{c['uncertain']:.1f}%",
                      help=f"Water probability between {CONF_LO:.0%} and {CONF_HI:.0%}: check these by eye")

            left, right = st.columns([3, 2], gap="large")
            with left:
                rows = []
                for l in options:
                    cl = conf_stats(cache[l], valid, thr)
                    agree = ""
                    if l != lbl:
                        a, b = (cache[l] >= thr) & valid, (prob >= thr) & valid
                        agree = f" · agrees {100 * (a & b).sum() / max((a | b).sum(), 1):.0f}%"
                    rows.append((short(l) + (" (shown)" if l == lbl else ""), cl["water"],
                                 MODEL_COLOR.get(l, BLUE), f"{cl['water']:.1f}%{agree}"))
                bars(rows, "Flooded share of the image, by model")
                if len(options) > 1:
                    st.caption("Agrees = overlap (IoU) of that model's water with the shown model's water.")
                hist, edges = np.histogram(prob[valid], bins=10, range=(0, 1))
                share = 100 * hist / max(hist.sum(), 1)
                rows = [(f"{edges[i]:.0%}–{edges[i + 1]:.0%}", share[i] * 100 / max(share.max(), 1e-6),
                         "#154a9a" if edges[i] >= thr else "#9db3d6", f"{share[i]:.1f}% of pixels")
                        for i in range(10)]
                bars(rows, "How sure is the model? Pixels by water probability")
                st.caption("Bars are scaled to the largest bin. Dark = counted as water at the current threshold.")
            with right:
                st.markdown("**What this shows**")
                notes = [f"**{c['water']:.1f}%** of the scene ({area(int((mask == 1).sum()))}) is mapped as water "
                         f"by **{short(lbl)}** at a {thr:.0%} threshold."]
                notes.append(f"The model is confident on most of the scene: average certainty "
                             f"**{c['certainty']:.0f}%**; {c['uncertain']:.1f}% of pixels are uncertain."
                             if c["uncertain"] < 10 else
                             f"**{c['uncertain']:.1f}%** of pixels are uncertain; the water area could shift "
                             f"noticeably with the threshold. Try the slider.")
                lo_, hi_ = (100 * ((prob >= t) & valid).sum() / max(valid.sum(), 1) for t in (0.7, 0.3))
                notes.append(f"Threshold sensitivity: between 30% and 70% the flooded share ranges "
                             f"**{lo_:.1f}% – {hi_:.1f}%**.")
                if nb == 15:
                    clear = valid & ~s2_missing
                    wc = 100 * (mask[clear] == 1).mean() if clear.any() else 0
                    wm = 100 * (mask[s2_missing] == 1).mean() if s2_missing.any() else 0
                    notes.append(f"Optical data is usable on {100 * clear.sum() / max(valid.sum(), 1):.0f}% of "
                                 f"the scene. Water share: {wc:.1f}% where optical is clear, {wm:.1f}% under the "
                                 "cloud mask (radar only there).")
                others = [l for l in options if l != lbl]
                if others:
                    o = others[0]
                    a, b = (cache[o] >= thr) & valid, (prob >= thr) & valid
                    only_o, only_s = (a & ~b).sum(), (b & ~a).sum()
                    notes.append(f"Compared with **{short(o)}**: {area(int(only_s))} water only in "
                                 f"{short(lbl)}, {area(int(only_o))} only in {short(o)}.")
                notes.append("These are all surface water, including the normal river channel, "
                             "not only flood water.")
                st.markdown("\n".join(f"- {t}" for t in notes))
            st.subheader("Maps")

            base = s1_gray(s1_db)
            cols = st.columns(3)
            cols[0].image(base, caption="Sentinel-1 VV radar", width="stretch")
            if nb == 15:
                cols[1].image(s2_rgb(img[N_S1:], s2_missing),
                              caption=f"Sentinel-2 true colour (grey = masked, {s2_missing.mean():.0%})",
                              width="stretch")
            else:
                cols[1].image(prob_img(prob, nodata), caption="Water probability (dark blue = high)",
                              width="stretch")
            cols[2].image(overlay(base, mask), caption=f"Flood map: {short(lbl)}", width="stretch")
            if nb == 15:
                with st.expander("Water probability map"):
                    legend([("#eef3fb", "0%"), ("#829fca", "50%"), ("#154a9a", "100% water"), (NODATA, "No data")])
                    st.image(prob_img(prob, nodata), width="stretch")

            # Download as GeoTIFF (mask + probability %)
            pct = np.clip(np.round(prob * 100), 0, 100).astype(np.uint8)
            pct[nodata] = NODATA_OUT
            buf = io.BytesIO()
            with MemoryFile() as mem:
                with mem.open(driver="GTiff", height=mask.shape[0], width=mask.shape[1], count=2,
                              dtype="uint8", crs=profile_crs, transform=transform, nodata=NODATA_OUT,
                              compress="deflate") as dst:
                    dst.write(mask, 1)
                    dst.write(pct, 2)
                buf.write(mem.read())
            stem = (path.stem if path else Path(up.name).stem)
            st.download_button("Download flood map (GeoTIFF)", buf.getvalue(), f"{stem}_flood.tif",
                               mime="image/tiff")
            st.caption("Band 1: 1 water / 0 not water / 255 no data. Band 2: water probability in %. "
                       "The map shows all surface water, including permanent rivers.")

# ---------------------------------------------------------------------------------------- tab 3
with tab_results:
    rows = []
    for name, rd in [("Radar only (S1)", "runs/s1_unet_r34"), ("Radar only, 100 epochs", "runs/s1_unet_r34_p100"),
                     ("S1+S2 plain", "runs/s1s2_unet_r34"), ("S1+S2 with optical dropout", "runs/s1s2_unet_r34_odrop")]:
        f = ROOT / rd / "best_eval.json"
        if f.exists():
            e = json.loads(f.read_text())
            rows.append({"Model": name, "Test water IoU": round(e["test"]["water_iou"], 3),
                         "Test F1": round(e["test"]["water_f1"], 3),
                         "Bolivia water IoU": round(e["bolivia"]["water_iou"], 3),
                         "Bolivia F1": round(e["bolivia"]["water_f1"], 3)})
    if rows:
        st.subheader("Held-out results")
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("Water IoU = overlap between predicted and true water (1 = perfect). "
                   "Bolivia is a country never seen in training.")
    figs = ROOT / "reports" / "figures"
    for fname, cap in [("eval3_model_comparison.png", "Model comparison"),
                       ("eval7_cloud_robustness.png", "Accuracy as clouds cover the optical image"),
                       ("eval8_qualitative.png", "Example predictions"),
                       ("nepal_koshi_2024-10-01.png", "Real scene: Koshi river, Nepal (Oct 2024)")]:
        if (figs / fname).exists():
            st.subheader(cap)
            st.image(str(figs / fname), width="stretch")
