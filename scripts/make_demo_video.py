"""Make the ~20 s narrated demo video shown on the Streamlit "Video demo" page.

    python scripts/make_demo_video.py            # -> app/assets/demo.mp4

Windows only for the voice: the narration uses the built-in Windows speech voices (System.Speech,
no download). Video encoding uses the ffmpeg bundled with `pip install imageio-ffmpeg`.
Needs the trained runs, the Sen1Floods11 chips, and the Koshi scene + flood map in ../scenes.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imageio_ffmpeg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import chip_path, load_chip  # noqa: E402
from src.io_utils import read_raster  # noqa: E402

DATA = ROOT / "data" / "sen1floods11" / "v1.1"
SCENES = ROOT.parent / "scenes"
OUT = ROOT / "app" / "assets" / "demo.mp4"
W, H, FPS, FADE = 1280, 720, 24, 8          # frame size, frame rate, crossfade frames
VOICE, RATE, GAP = "Microsoft Zira Desktop", 1, 0.2   # voice, speed (-10..10), pause after a line (s)

BG, TEXT, MUTED = "#111418", "#f2f2f2", "#a9b0b8"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

NARRATION = [
    "This project maps floods from space with deep learning.",
    "Floods bring clouds, but Sentinel-1 radar sees straight through them.",
    "A U-Net trained on real flood events marks every water pixel.",
    "Trained with simulated clouds, it stays accurate when the optical image is hidden.",
    "Here it maps fifty-two square kilometres of water in Nepal.",
]


# ------------------------------------------------------------------------------------ audio
def tts(text: str, wav: Path) -> float:
    """Speak `text` into a WAV file with a Windows voice; return its length in seconds."""
    ps = (f"Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          f"$s.SelectVoice('{VOICE}'); $s.Rate = {RATE}; "
          f"$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, 16, 1); "
          f"$s.SetOutputToWaveFile('{wav}', $f); $s.Speak(\"{text}\"); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    with wave.open(str(wav)) as w:
        return w.getnframes() / w.getframerate()


def concat_wavs(parts: list[Path], gaps: list[float], out: Path) -> None:
    chunks, rate = [], 22050
    for p, g in zip(parts, gaps):
        with wave.open(str(p)) as w:
            rate = w.getframerate()
            chunks.append(np.frombuffer(w.readframes(w.getnframes()), np.int16))
        chunks.append(np.zeros(int(g * rate), np.int16))
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(np.concatenate(chunks).tobytes())


# ------------------------------------------------------------------------------------ imagery
def s1_gray(s1_db):
    vv = np.nan_to_num(np.where(s1_db[0] == -9999, np.nan, s1_db[0]), nan=-30.0)
    return np.clip((vv + 25) / 25, 0, 1)


def s2_rgb(s2):
    img = np.nan_to_num(s2[[3, 2, 1]] / 10000).transpose(1, 2, 0)
    ok = (img > 0).any(-1)
    return np.clip(img / max(np.percentile(img[ok], 98), 1e-6), 0, 1) if ok.any() else img


def overlay(gray, mask, color=BLUE, alpha=0.65):
    out = np.stack([gray] * 3, -1)
    c = np.array(matplotlib.colors.to_rgb(color))
    out[mask] = (1 - alpha) * out[mask] + alpha * c
    return out


def predict(run: str, x: np.ndarray) -> np.ndarray:
    import torch
    from src.evaluate import load_checkpoint
    from src.predict import sliding_window_prob
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_checkpoint(ROOT / run / "best.pt", dev)
    return sliding_window_prob(model, x, dev, amp=cfg["train"].get("amp", True))


# ------------------------------------------------------------------------------------ slides
def canvas(title: str | None = None):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    if title:
        fig.text(0.04, 0.9, title, color=TEXT, fontsize=30, fontweight="bold", va="center")
    return fig


def panel(fig, rect, img, label, cmap=None):
    ax = fig.add_axes(rect)
    ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="lanczos")
    ax.set_axis_off()
    ax.apply_aspect()
    pos = ax.get_position()  # actual image box after keeping the aspect ratio
    fig.text(pos.x0, pos.y0 - 0.015, label, color=MUTED, fontsize=15, va="top")
    return ax


def to_array(fig) -> np.ndarray:
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return a


def subtitle(frame: np.ndarray, text: str) -> np.ndarray:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(frame)
    ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0, H - 70), W, 70, color="black", alpha=0.55))
    ax.text(W / 2, H - 35, text, color="white", fontsize=19, ha="center", va="center")
    return to_array(fig)


def slide_title():
    x, _ = load_chip(DATA, "Mekong_1443339", "s1")
    fig = canvas()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(x[0][100:100 + 288], cmap="gray", alpha=0.35, aspect="auto")  # 512x288 = 16:9 crop
    ax.set_axis_off()
    fig.text(0.06, 0.6, "Flood mapping from space", color=TEXT, fontsize=50, fontweight="bold")
    fig.text(0.06, 0.5, "Sentinel-1 radar + Sentinel-2 optical  ·  U-Net deep learning",
             color=MUTED, fontsize=22)
    fig.text(0.06, 0.42, "Trained on Sen1Floods11: 446 hand-labelled chips, 11 flood events",
             color=MUTED, fontsize=18)
    return to_array(fig)


def slide_clouds():
    chip = "India_80221"
    s1 = read_raster(chip_path(DATA, chip, "S1Hand"))
    s2 = read_raster(chip_path(DATA, chip, "S2Hand"))
    fig = canvas("Clouds hide floods. Radar does not.")
    panel(fig, [0.08, 0.16, 0.38, 0.66], s2_rgb(s2), "Sentinel-2 optical: partly hidden by cloud")
    panel(fig, [0.54, 0.16, 0.38, 0.66], s1_gray(s1), "Sentinel-1 radar: water shows as dark", "gray")
    return to_array(fig)


def slide_model():
    chip = "Mekong_1443339"
    x, y = load_chip(DATA, chip, "s1")
    pred = predict("runs/s1_unet_r34", x) >= 0.5
    valid = y != 255
    iou = (pred & (y == 1) & valid).sum() / max(((pred | (y == 1)) & valid).sum(), 1)
    g = x[0]
    fig = canvas("A U-Net marks every water pixel")
    panel(fig, [0.04, 0.16, 0.29, 0.66], g, "Radar input", "gray")
    panel(fig, [0.355, 0.16, 0.29, 0.66], overlay(g, pred), "Model prediction (blue = water)")
    panel(fig, [0.67, 0.16, 0.29, 0.66], overlay(g, (y == 1)), f"Hand label  ·  overlap IoU {iou:.2f}")
    return to_array(fig)


def slide_robust():
    import csv
    rows = {r["run"]: r for r in csv.DictReader(open(ROOT / "reports/tables/cloud_robustness.csv",
                                                     encoding="utf-8-sig")) if r["split"] == "test"}
    cols, xs = ["clean", "cloud_25", "cloud_50", "cloud_75", "cloud_100"], [0, 25, 50, 75, 100]
    fig = canvas("Robust to clouds")
    ax = fig.add_axes([0.09, 0.2, 0.56, 0.6], facecolor=BG)
    for run, name, c in [("s1_unet_r34", "Radar only", BLUE),
                         ("s1s2_unet_r34_odrop", "Radar + optical,\ntrained with clouds", AQUA),
                         ("s1s2_unet_r34", "Radar + optical, plain", ORANGE)]:
        ys = [float(rows[run][k]) for k in cols]
        ax.plot(xs, ys, color=c, lw=3.5, marker="o", ms=9)
        ax.text(103, ys[-1], name, color=c, fontsize=15, va="center")
    ax.set_xlim(-3, 100), ax.set_ylim(0, 0.9)
    ax.set_xlabel("Cloud cover over the optical image (%)", color=MUTED, fontsize=15)
    ax.set_ylabel("Water IoU (test set)", color=MUTED, fontsize=15)
    ax.tick_params(colors=MUTED, labelsize=13)
    ax.grid(color="#2a3038", lw=1)
    for s in ax.spines.values():
        s.set_visible(False)
    return to_array(fig)


def slide_koshi():
    with rasterio.open(SCENES / "koshi_s1s2_2024-10-01.tif") as src:
        s1 = src.read([1, 2]).astype(np.float32)
        px_km2 = abs(src.transform.a * src.transform.e) / 1e6
    m = rasterio.open(SCENES / "koshi_2024-10-01_flood_s1s2_unet_r34_odrop.tif").read(1)
    g = s1_gray(s1)
    fig = canvas("Real scene: Koshi river, Nepal · 1 Oct 2024")
    h, w = g.shape
    width = 0.66 * (H / W) * w / h
    width = 0.6 * (H / W) * w / h
    panel(fig, [0.05, 0.2, width, 0.6], g, "Sentinel-1 radar", "gray")
    panel(fig, [0.07 + width, 0.2, width, 0.6], overlay(g, m == 1), "Model flood map (blue = water)")
    x0 = 0.1 + 2 * width
    fig.text(x0, 0.6, f"{(m == 1).sum() * px_km2:.0f} km²", color=TEXT, fontsize=48, fontweight="bold")
    fig.text(x0, 0.52, "of water mapped", color=MUTED, fontsize=20)
    fig.text(x0, 0.4, f"{100 * (m == 1).sum() / (m != 255).sum():.0f}% of the scene", color=MUTED, fontsize=20)
    return to_array(fig)


# ------------------------------------------------------------------------------------ video
def ken_burns(img: np.ndarray, t: float, zoom=0.04) -> np.ndarray:
    """Slow zoom-in: t in [0,1]."""
    s = 1 + zoom * t
    cw, ch = int(W / s), int(H / s)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    return np.asarray(Image.fromarray(img[y0:y0 + ch, x0:x0 + cw]).resize((W, H), Image.BILINEAR))


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        wavs, durs = [], []
        for i, line in enumerate(NARRATION):
            wavs.append(tmp / f"line{i}.wav")
            durs.append(tts(line, wavs[-1]) + GAP)
            print(f"line {i}: {durs[-1]:.2f}s  {line}")
        concat_wavs(wavs, [GAP] * len(wavs), tmp / "voice.wav")
        print(f"total {sum(durs):.1f}s")

        slides = [slide_title(), slide_clouds(), slide_model(), slide_robust(), slide_koshi()]
        slides = [subtitle(s, line) for s, line in zip(slides, NARRATION)]

        writer = imageio_ffmpeg.write_frames(
            str(OUT), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p", quality=None, bitrate="1500k",
            audio_path=str(tmp / "voice.wav"), audio_codec="aac",
            output_params=["-shortest", "-movflags", "+faststart"], macro_block_size=16)
        writer.send(None)
        for i, (img, d) in enumerate(zip(slides, durs)):
            n = int(round(d * FPS))
            for f in range(n):
                frame = ken_burns(img, f / n)
                if i + 1 < len(slides) and f >= n - FADE:  # crossfade into the next slide
                    a = (f - (n - FADE) + 1) / (FADE + 1)
                    frame = ((1 - a) * frame + a * ken_burns(slides[i + 1], 0)).astype(np.uint8)
                writer.send(np.ascontiguousarray(frame))
        writer.close()
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
