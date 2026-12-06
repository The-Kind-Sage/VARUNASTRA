# VARUNASTRA

**Flood mapping from satellite imagery with deep learning.**
VARUNASTRA takes a Sentinel-1 radar (or Sentinel-2 optical) image and marks every pixel as **water/flood** or **not water**, then reports how much area is flooded.

> Varunastra: the weapon of Varuna, Vedic god of the waters.

---

## Why radar?
Floods usually happen under heavy cloud. Optical satellites can't see through it, but **Sentinel-1 SAR** sees through clouds, day and night. That's why VARUNASTRA trains on radar by default (`modality: s1`). Optical bands can be added (`s1s2`) for cloud-free scenes.

## Dataset

**Main: [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11)** (CVPR Workshops 2020)
- 4,831 chips (512×512) from 11 flood events on 6 continents, with Sentinel-1 VV/VH and 13-band Sentinel-2 co-registered.
- ~450 **hand-labeled** chips with fixed train / valid / test splits, plus a **Bolivia** split from a country never seen in training (tests generalisation).
- Labels: `-1` no data, `0` not water, `1` water.

**Upgrade path: [Kuro Siwo](https://github.com/Orion-AI-Lab/KuroSiwo)** (NeurIPS 2024): 43 flood events, pre/post-flood SAR + DEM, ~67k labeled chips.

| Dataset | Sensor | Good for |
|---|---|---|
| **Sen1Floods11** | S1 + S2 | starting point, standard benchmark |
| Kuro Siwo | S1 + DEM | more data, change detection |
| MMFlood | S1 + DEM + hydrography | terrain context |
| WorldFloods | S2 | optical-only models |
| UrbanSARFloods | S1 SLC + coherence | floods in cities |

## Pipeline

```
download → preprocess (clip/scale dB, mask no-data) → augment (crop, flips, rot90)
→ U-Net (ResNet-34 encoder, ImageNet weights adapted to 2 / 13 / 15 bands)
→ loss: weighted cross-entropy + Dice → early stopping on validation water IoU
→ evaluate on test + Bolivia → sliding-window inference → flood map GeoTIFF + km²
```

## Project structure

```
VARUNASTRA/
├── configs/sen1floods11.yaml        all hyperparameters
├── flood_mapping_colab.ipynb        end-to-end notebook (Colab, local GPU)
├── COLAB_LOCAL_RUNTIME.md           connect Colab to your own GPU
├── scripts/
│   ├── download_sen1floods11.py     dataset download over HTTPS (no gsutil)
│   ├── download_sen1floods11.sh     same with gsutil
│   └── export_s1_gee.py             get a fresh Sentinel-1 scene for any area
├── src/
│   ├── preprocess.py                band normalisation (train = inference)
│   ├── io_utils.py                  GeoTIFF reading
│   ├── data.py                      dataset, splits, augmentation
│   ├── model.py                     U-Net builder + CE/Dice loss
│   ├── metrics.py                   IoU, F1, precision, recall
│   ├── train.py  evaluate.py  predict.py
└── tests/test_data_and_metrics.py
```

## Setup

Tested target: Windows 11, Python 3.12–3.14, NVIDIA RTX 50-series laptop GPU.

```bat
py -3.14 -m venv flood-env
flood-env\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> RTX 50-series GPUs need the **CUDA 12.8 (cu128)** PyTorch build. Older builds fail with an `sm_120` / "no kernel image" error.

## Get the data

```bat
python scripts\download_sen1floods11.py --dest data\sen1floods11
:: radar only (smaller):
python scripts\download_sen1floods11.py --dest data\sen1floods11 --modalities S1Hand LabelHand
python tests\test_data_and_metrics.py
```

## Train, evaluate, predict

```bat
python -m src.train    --config configs\sen1floods11.yaml
python -m src.evaluate --ckpt runs\s1_unet_r34\best.pt
python -m src.predict  --ckpt runs\s1_unet_r34\best.pt --input scene.tif --out flood_map.tif --save_prob
```

The output GeoTIFF opens in QGIS. Band 1 is the mask (`1` water, `255` no data). Band 2 is the water probability in %.

## Use it from Google Colab (with your own GPU)

Open `flood_mapping_colab.ipynb` in Colab and connect to a **local runtime**. The notebook runs on your laptop's GPU, step by step from install to flood map. See [`COLAB_LOCAL_RUNTIME.md`](COLAB_LOCAL_RUNTIME.md).

## Map a new flood

```bat
earthengine authenticate
python scripts\export_s1_gee.py --project <gcp-project> --bbox 85.20 27.60 85.45 27.80 --start 2024-09-26 --end 2024-10-02 --name ktm
python -m src.predict --ckpt runs\s1_unet_r34\best.pt --input ktm.tif --out ktm_flood.tif
```

## Deployment (planned)

| Part | Where | Notes |
|---|---|---|
| Web map UI | Vercel (free) | static / Next.js frontend |
| Model API | Google Cloud Run or Hugging Face ZeroGPU | ONNX export, CPU or GPU inference |

The model can't run on Vercel functions: the bundle limit is 500 MB and requests are capped at 4.5 MB.

## Roadmap
- [ ] Compare `s1` vs `s1s2` on the Bolivia split
- [ ] Try other encoders (EfficientNet-B4, MiT-B2) and U-Net++ / DeepLabV3+
- [ ] Pretrain on Sen1Floods11 weak labels, then fine-tune on hand labels
- [ ] Separate new flood water from permanent water (JRC layer / Kuro Siwo pre-post)
- [ ] Add DEM / HAND channel to cut radar-shadow false alarms in hilly Nepal
- [ ] ONNX export + web demo
- [ ] Flood *forecasting* from rainfall + river gauges, using these maps as labels

## Security
Credentials, tokens, datasets, imagery and model weights are excluded by `.gitignore`. Never commit Earth Engine / GCP service-account keys or `.env` files.

## Credits
- Sen1Floods11: Bonafilia et al., CVPR Workshops 2020
- Kuro Siwo: Bountos et al., NeurIPS 2024 Datasets & Benchmarks
- [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
