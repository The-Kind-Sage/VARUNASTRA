# VARUNASTRA

**Flood mapping from satellite imagery with deep learning.** Varunastra: the weapon of Varuna, Vedic god of the waters.

Semantic segmentation of flood water (water / not water) from **Sentinel-1 radar** (optionally plus
**Sentinel-2 optical**) with a U-Net in PyTorch, trained on **Sen1Floods11**. It is built to run on
Windows with an RTX 50-series GPU, from a script or from Colab connected to a local runtime.

## Why Sen1Floods11

- **The standard benchmark** for S1/S2 flood segmentation. Results are directly comparable with the literature.
- **S1 and S2 co-registered** on the same 512×512 chips (10 m), so radar-only vs radar+optical is a one-line config change.
- **Hand labels** (446 chips, 11 flood events, 6 continents) with an explicit *no data* class. They are cleaner than the
  weak (Otsu / Sen2Cor) labels most large datasets use.
- **Bolivia held out** as a whole country: a real out-of-distribution test of generalisation to a new region.
- Small (~3.5 GB with S2, ~1 GB S1 only), so the whole training set fits in RAM and an epoch takes seconds.

**Upgrade path: Kuro Siwo** (43 flood events, multi-temporal **pre- and post-event SAR**, DEM, larger and more recent).
It is the natural next dataset for change-detection models, which tell *flood* apart from *normally wet*.

| Dataset | Sensor | Labels | Size / scope | Notes |
|---|---|---|---|---|
| **Sen1Floods11** (used) | S1 + S2 | 446 hand + 4,385 weak | 11 events | Standard benchmark, Bolivia OOD split |
| Kuro Siwo | S1 (pre + post), DEM | Expert-annotated | 43 events, global | Best next step; change detection |
| MMFlood | S1, DEM, hydrography | Copernicus EMS maps | 95 events, 42 countries | Multi-modal, EMS-derived labels |
| WorldFloods | S2 only | Mostly EMS/UNOSAT vector maps | 119 events | Optical; cloud-masked; ml4floods tooling |
| UrbanSARFloods | S1 (SLC coherence + intensity) | Semi-automatic + manual | 18 events | Floods in **urban** areas, where SAR is hard |
| ETCI 2021 | S1 VV/VH | Semi-automatic | Tens of thousands of 256² tiles | Competition data, some label noise |
| FloodNet | UAV RGB (cm-scale) | Hand, 10 classes | Hurricane Harvey | Post-disaster drone imagery, not satellite |

## Why radar is the default

Floods come with **clouds**: the storm that causes the flood usually hides it from optical satellites for days.
C-band SAR (Sentinel-1) sees through cloud, day or night. Calm open water is a near-mirror that reflects the
radar pulse away from the sensor, so it looks **dark** in VV/VH backscatter. Sentinel-2 helps when skies are clear,
which is why `s1s2` is the first experiment below.

## Results

Four U-Net (ResNet-34) models trained on the Sen1Floods11 hand-labeled split, on one RTX 5070 Laptop GPU.
**Test** = held-out chips from the 10 training countries. **Bolivia** = a country never seen in training.

| Model | Input | Test water IoU | Test F1 | Bolivia water IoU | Bolivia F1 |
|---|---|---|---|---|---|
| `s1_unet_r34` | radar (VV, VH) | 0.668 | 0.801 | 0.628 | 0.772 |
| `s1_unet_r34_p100` | radar, 100 epochs | 0.684 | 0.812 | 0.627 | 0.771 |
| `s1s2_unet_r34` | radar + optical (15 bands) | **0.843** | **0.915** | **0.777** | **0.874** |
| `s1s2_unet_r34_odrop` | radar + optical, optical dropout | 0.826 | 0.904 | 0.753 | 0.859 |

**Clouds change the ranking.** With synthetic cloud cover over the optical bands (test water IoU):

| Model | Clear | 25% cloud | 50% | 75% | 100% |
|---|---|---|---|---|---|
| radar only | 0.668 | 0.668 | 0.668 | 0.668 | 0.668 |
| radar + optical | 0.843 | 0.639 | 0.431 | 0.264 | 0.075 |
| radar + optical, optical dropout | 0.826 | 0.787 | 0.748 | 0.691 | 0.548 |

The plain radar + optical model is the most accurate on clear chips but collapses under clouds. Training with
**optical dropout** keeps it above radar-only up to about 75% cloud cover, so it is the model to use on real scenes.

Real scene: the **Koshi river flood in Nepal, 1 October 2024** (`reports/figures/nepal_koshi_2024-10-01.png`).

![Model comparison](reports/figures/eval3_model_comparison.png)

All figures and the numbers behind them: [`reports/REPORT_FIGURES.md`](reports/REPORT_FIGURES.md).

## Pretrained models

The trained checkpoints are too large for git (about 98 MB each), so they are attached to the
[v1.0 release](https://github.com/The-Kind-Sage/VARUNASTRA/releases/tag/v1.0):

| File | Use it when | Put it at |
|---|---|---|
| `s1s2_unet_r34_odrop.pt` | Sentinel-2 is mostly clear or partly cloudy | `runs/s1s2_unet_r34_odrop/best.pt` |
| `s1_unet_r34.pt` | heavy cloud / monsoon overcast, or a radar-only export | `runs/s1_unet_r34/best.pt` |

Then run `python -m src.predict --ckpt runs/s1s2_unet_r34_odrop/best.pt --input scene.tif --out flood_map.tif`,
or the Streamlit app below.

## Pipeline

```
 GCS bucket (HTTPS)          scripts/download_sen1floods11.py
        │
        ▼
 data/sen1floods11/v1.1/  S1Hand (VV,VH dB) · S2Hand (13 bands) · LabelHand (-1/0/1) · splits/*.csv
        │   src/io_utils.py (rasterio → tifffile fallback)
        ▼
 src/preprocess.py    S1: NaN→-30 dB, clip VV[-30,0] VH[-35,-5] → [0,1]   S2: /10000 → [0,1]
                      label: -1 → 255 (ignored)          ◄── same code used by predict.py
        ▼
 src/data.py          RAM cache · random crop 256 · rot90 · flip
        ▼
 src/model.py         smp U-Net (ResNet-34, ImageNet weights, 2/13/15 input channels)
                      loss = weighted CE [1, 3] + soft Dice(water), no-data ignored
        ▼
 src/train.py         AdamW · cosine LR · AMP · best.pt on val water IoU · early stopping
        ▼
 src/evaluate.py      test + Bolivia → best_eval.json (water IoU / F1 / precision / recall / mIoU / acc)
        ▼
 src/predict.py       any GeoTIFF → 512 tiles, 128 overlap, tapered blend → uint8 flood map GeoTIFF
                      (new scenes: scripts/export_s1_gee.py → Google Drive)
```

## How to run (PowerShell)

```powershell
D:\Flood\flood-env\Scripts\activate
cd D:\Flood\VARUNASTRA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # cu128 is required for RTX 50xx
pip install -r requirements.txt

python scripts/download_sen1floods11.py                 # S1Hand S2Hand LabelHand + splits (resumable)
python tests/test_data_and_metrics.py                   # torch-free sanity tests
python -m src.train --config configs/sen1floods11.yaml  # -> runs/s1_unet_r34/{best.pt,history.json}
python -m src.evaluate --ckpt runs/s1_unet_r34/best.pt  # -> runs/s1_unet_r34/best_eval.json
python -m src.predict --ckpt runs/s1_unet_r34/best.pt --input scene.tif --out flood_map.tif --save_prob
```

Or open `flood_mapping_colab.ipynb` (see `COLAB_LOCAL_RUNTIME.md` to drive it from Colab on your own GPU).

**Your own area** (e.g. Nepal): export a scene with Earth Engine, download it from Drive, then predict:

```powershell
pip install earthengine-api; earthengine authenticate
# radar only (2 bands) -> for s1 models, works in any weather
python scripts/export_s1_gee.py --bbox 86.8 26.3 87.3 26.8 --start 2024-08-01 --end 2024-08-15 --project <your-gee-project>
# radar + cloud-masked Sentinel-2 L1C composite (15 bands) -> for s1s2 models (also usable by s1 models)
python scripts/export_s1_gee.py --bbox 86.8 26.3 87.3 26.8 --start 2024-08-01 --end 2024-08-15 --project <your-gee-project> --with_s2 --s2_start 2024-07-28 --s2_end 2024-08-18
```

`--with_s2` masks clouds (s2cloudless) and **cloud shadows**, then prints the clear-sky fraction.
Shadows matter because they look like water to the optical bands. A shadow is a pixel that is dark in
NIR and lies within `--shadow_dist_km` of a cloud, on the side away from the sun. Masked pixels are
written as 0 ("no optical data"), and there the model relies on radar.

- On the Koshi test scene, shadow masking removed about 90% of the false water that only the S1+S2
  model had mapped.
- Agreement with the radar-only map rose from IoU 0.76 to 0.83.
- The cost: L1C has no water class to protect real water, so open water near clouds loses its optical
  data too. On Koshi, clear S2 fell from 64% to 44%.
- `--no_shadow_mask` turns shadow masking off. `--nir_dark` and `--mask_buffer_m` tune it.

Which model to use:

| Situation | Checkpoint |
|---|---|
| S2 mostly clear or partly cloudy (clear fraction ≳ 50%) | `runs/s1s2_unet_r34_odrop/best.pt` (radar + optical, trained with optical dropout) |
| Little or no clear S2 (monsoon overcast), or S1-only export | `runs/s1_unet_r34/best.pt` (radar only) |

Don't use the plain `s1s2_unet_r34` model on real scenes: without optical dropout it fails wherever
the optical bands are cloudy or missing (water IoU about 0.07 under clouds).

Output flood maps: band 1 = 1 water / 0 not water / 255 no data. With `--save_prob`, band 2 = P(water) in %.
Note that the model maps **all surface water**, including rivers and lakes, not only flood water (see below).

## Interactive demo (Streamlit)

```powershell
pip install streamlit
streamlit run app/streamlit_app.py
```

It opens at http://localhost:8501 and has three tabs:

- **Benchmark chips:** pick a held-out test or Bolivia chip and compare the models with the hand label
  (blue = found, orange = false alarm, yellow = missed water). The cloud slider covers the optical
  image: at 60–75% "real-looking clouds" the plain S1+S2 model breaks, while radar-only and the
  optical-dropout model keep working. "Flood insights" shows each model's flooded % of the chip against
  the truth, how much of the real water it found, its false alarms, its confidence and what clouds did
  to it. The maps switch between errors and water probability.
- **Your own scene:** run a model on a 2- or 15-band GeoTIFF (upload it, or put it in `../scenes`,
  or set `FLOOD_SCENES`). It shows the water area and lets you download the flood map.
- **Results:** the headline metrics table and the main report figures.

The sidebar also has a **Video demo** page: a 20-second narrated overview (`app/assets/demo.mp4`).
Rebuild it with `pip install imageio-ffmpeg` and `python scripts/make_demo_video.py`; the narration
uses the built-in Windows voices.

To show someone on the same Wi-Fi, give them the "Network URL" Streamlit prints. It needs the trained
`runs/*/best.pt` checkpoints; the benchmark tab also needs the downloaded dataset.

## Next experiments

1. **Done: `s1s2` vs `s1`.** Optical input lifts test IoU from 0.67 to 0.84, and optical dropout keeps that gain under clouds (see Results).
2. **Encoders / architectures**: `efficientnet-b4`, `resnet50`, `mit_b2` (SegFormer encoder) with `Unet`,
   `UnetPlusPlus`, `DeepLabV3Plus`. Lower `batch_size` if VRAM runs out.
3. **Weak-label pretraining**: pretrain on the 4,385 Sen1Floods11 weakly labelled chips (S1 Otsu labels), then fine-tune on hand labels.
4. **Flood vs permanent water**: subtract the JRC Global Surface Water occurrence layer (e.g. >80% occurrence = permanent)
   so the output is *new* water only.
5. **DEM / HAND channel for Nepal**: in steep terrain, radar shadow looks like water. Height Above Nearest Drainage
   (from a DEM such as Copernicus GLO-30) as an extra channel suppresses these false positives. Kuro Siwo ships a DEM.
6. **Forecasting is a separate problem**: this project maps floods *observed* in an image. Predicting floods before
   they happen needs rainfall, river gauges and hydrological or sequence models. Keep it a separate project.

## Security

Datasets, imagery, checkpoints, credentials and `.env` files are excluded by `.gitignore`.
Never commit Earth Engine / GCP service-account keys.

## Credits

- Sen1Floods11: Bonafilia et al., CVPR Workshops 2020
- Kuro Siwo: Bountos et al., NeurIPS 2024 Datasets & Benchmarks
- [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)

---

## Run it online (Streamlit Community Cloud)

The `streamlit_cloud/` folder is a ready-made entry point for [Streamlit Community Cloud](https://share.streamlit.io),
which hosts the dashboard for free on CPU:

1. Sign in at share.streamlit.io with GitHub and click **Create app**.
2. Repository: this repo. Branch: the one that contains `streamlit_cloud/`. Main file path: `streamlit_cloud/streamlit_app.py`.
3. Deploy. Streamlit installs the CPU-only packages from `streamlit_cloud/requirements.txt`; the first start takes a few minutes.

Local setup is unchanged: the root `requirements.txt` still targets a CUDA GPU.
