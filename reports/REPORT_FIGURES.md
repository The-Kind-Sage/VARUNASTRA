# Report figures and tables

Regenerate everything (about 2 minutes, needs the trained runs in `runs/`):

```powershell
python scripts/make_report_figures.py
```

Figures are PNG at 200 dpi in `reports/figures/`. Every number shown is also in a CSV in `reports/tables/`,
so you can build report tables from them. Each run's model colour is the same in every figure:
blue = radar only (S1), orange = radar + optical (S1+S2), green = S1+S2 with optical dropout,
yellow = radar trained 100 epochs.

## Exploratory data analysis (5 types)

| # | File | What it shows | Suggested caption / key finding |
|---|---|---|---|
| EDA 1 | `eda1_dataset_composition.png` | Chips per country (flood event) and split | 446 hand-labeled 512×512 chips from 11 flood events: 252 train, 89 validation, 90 test, plus 15 Bolivia chips held out entirely to test generalisation to an unseen region. |
| EDA 2 | `eda2_class_balance.png` | (a) water / not-water / no-data pixel shares per split; (b) histogram of per-chip water fraction | Water is only 10.6% of labelled pixels, and the median chip is 2.5% water. 13% of pixels are no-data (27% in Bolivia). This imbalance motivates the class-weighted cross-entropy (water weight 3) plus Dice loss. |
| EDA 3 | `eda3_feature_distributions.png` | VV and VH backscatter histograms, S2 spectral signature, and NDWI for water vs land | Water is darker in radar (median VV −17.5 dB vs −9.5 dB for land; VH −25.4 vs −16.0 dB), but the distributions overlap, which limits radar-only accuracy. Optically, water absorbs NIR and SWIR (B8–B12), and NDWI separates the classes cleanly under clear sky. |
| EDA 4 | `eda4_correlation_heatmap.png` | Pearson correlation between all 15 inputs, VV−VH, NDWI, MNDWI and the water label | The label correlates most with MNDWI (+0.79) and NDWI (+0.70), then B8A/VH (−0.59) and VV (−0.54). The visible bands (B1–B5) and the red-edge/NIR bands (B6–B8A) are each highly inter-correlated (r > 0.9), so the 13 S2 bands are largely redundant. |
| EDA 5 | `eda5_sample_gallery.png` | One example chip per event: S1 VV, S2 true colour, hand label | Water appears dark in radar. The Ghana chip is fully cloud-covered in S2, yet its water is clearly visible in radar, which is the core argument for radar-based flood mapping. |

## Model evaluation

| # | File | What it shows | Suggested caption / key finding |
|---|---|---|---|
| Eval 1 | `eval1_training_curves.png` | Training loss and validation water IoU per epoch for all 4 runs | Radar-only models level off at about 0.65 validation IoU, while S1+S2 reaches 0.84. Running the full 100 epochs without early stopping gave no gain for radar only. |
| Eval 2 | `eval2_confusion_matrices.png` | Row-normalised confusion matrices with pixel counts, 3 models × (test, Bolivia) | The main radar-only error is missed water (22.5% of water pixels on test); false alarms are rare (2.3%). Optical input cuts the misses to 8–10%. |
| Eval 3 | `eval3_model_comparison.png` | Water IoU, F1, precision and recall for all 4 runs on test and Bolivia | Test water IoU: S1 0.668, S1+S2 0.843, S1+S2 with dropout 0.826, S1 (100 epochs) 0.684. Bolivia: 0.628 / 0.777 / 0.753 / 0.627. |
| Eval 4 | `eval4_pr_threshold.png` | Pixel precision-recall curves (AP) and water IoU vs decision threshold (test) | AP: S1 0.852, S1+S2 0.961, with dropout 0.950. IoU stays flat across thresholds 0.3–0.7, so the default 0.5 is within 0.002 IoU of the best threshold for every model. |
| Eval 5 | `eval5_per_chip_iou.png` | Distribution of per-chip water IoU (box + dots) | Per-chip performance varies far more than the pooled scores suggest. Median per-chip IoU on test: S1 0.45, S1+S2 0.67, with dropout 0.64. Chips with little water drive the low tail. |
| Eval 6 | `eval6_per_country_iou.png` | Water IoU pooled per flood event | Radar-only works well on large open rivers (Mekong 0.85, Sri Lanka 0.83) and badly in Pakistan (0.20) and Somalia (0.43). In those two events optical input helps most, lifting them to 0.69–0.81. |
| Eval 7 | `eval7_cloud_robustness.png` | Water IoU vs synthetic cloud cover over the optical bands | The plain S1+S2 model collapses under clouds (0.07 at 100% cover) and drops below radar only from about 25% cover. With optical dropout it stays above radar only up to about 75% cover (test). |
| Eval 8 | `eval8_qualitative.png` | S1, S2, label and error maps (TP / FP / FN) for 5 test chips | Radar-only errors sit on river banks, flooded vegetation and urban/agricultural areas (Spain, Somalia). Optical input with dropout removes most missed water. |

## Tables (`reports/tables/`)

| File | Contents |
|---|---|
| `chip_stats.csv` | Per chip: split, country, water / land / no-data pixels, S1 NaN fraction, bright (cloud-like) fraction |
| `dataset_composition.csv` | Chips per country and split |
| `class_balance.csv` | Pixel counts and shares per split |
| `correlation_matrix.csv` | Full correlation matrix behind EDA 4 |
| `confusion_matrices.csv` | TN / FP / FN / TP and all metrics per model and split |
| `model_comparison.csv` | Water IoU / F1 / precision / recall for all 4 runs |
| `pr_threshold.csv` | Average precision, IoU at 0.5, best threshold and its IoU |
| `per_chip_iou.csv` | Water IoU for every test / Bolivia chip and model |
| `per_country_iou.csv` | Pooled water IoU per country and model |
| `cloud_robustness.csv` | Water IoU per cloud-cover level and model |

## Notes for the methods section

- **How the metrics are computed:** all metrics are pixel-level for the water class. No-data pixels (label −1) are excluded, and the decision threshold is 0.5 unless stated otherwise.
- **Per-chip IoU** leaves out chips with fewer than 100 water pixels, where IoU is undefined or unstable. That leaves 81 of 90 test chips and 13 of 15 Bolivia chips.
- **EDA pixel sample:** EDA 3 and EDA 4 use a random sample of up to 1,500 labelled pixels per chip, 660,000 pixels in total.
- **Synthetic clouds (Eval 7)** are smooth random patches filled with real cloud spectra taken from training chips. Sen1Floods11 can't measure under-cloud accuracy directly, because most cloudy pixels are labelled no-data.
- **Single seed:** each configuration was trained once. Differences of about 0.01–0.02 IoU are within run-to-run noise.
