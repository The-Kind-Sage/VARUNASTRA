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

