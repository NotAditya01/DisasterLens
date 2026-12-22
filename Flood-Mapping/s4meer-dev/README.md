# FloodMapper Workspace — `s4meer-dev`

**Contributor:** Sameer ([@s4meer-dev](https://github.com/s4meer-dev))  
**Current Task:** Issue `#113` (*Issue 5: Train the SVM Baseline*)

---

## Dataset & Problem Framing

All experiments use the **STURM-Flood** Sentinel-1 / Sentinel-2 flood mapping dataset referenced in [`Flood-Mapping/README.md`](../README.md):

- **Kaggle Mirror:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo – STURM-Flood Dataset](https://zenodo.org/records/12748983)

### Target Definition & NoData Handling
- **Positive class (`1`):** `mask == 1` (active floodwater only).
- **Negative class (`0`):** `{0, 2, 3, 4, 5}` (dry land and permanent/non-flood classes).
- **Excluded pixels:** `mask == 99` (NoData), non-finite pixels, and all-zero sensor pixels are masked out before sampling and evaluation.

---

## Leakage-Free Event Splits (`splits.csv`)

Tiles are grouped by flood event (`ems_code`) across all `24,277` tiles (`60` events total), with **zero shared events** between `train`, `val`, and `test`. The `test` split remains untouched for final benchmarking.

| Split | Events | Total Tiles | Sentinel-1 Tiles | Sentinel-2 Tiles | Flood % (Class 1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 33 | 16,964 | 15,165 | 1,799 | 21.70% |
| `val` | 7 | 3,734 | 3,337 | 397 | 25.43% |
| `test` | 20 | 3,579 | 3,100 | 479 | 12.91% |

---

## SVM Baseline Pipeline (`svm_baseline.ipynb`)

1. **Pixel Sampling & Feature Engineering**
   - Reused balanced stratified training sampling (`8,000` training pixels per sensor, 50% flood / 50% non-flood) and full-tile unstratified validation sampling (`200,220` pixels for Sentinel-1 at `26.45%` flood; `119,100` pixels for Sentinel-2 at `16.55%` flood).
   - **Sentinel-1 (`9` features):** `VV`, `VH`, `VV - VH`, `VH / |VV|`, backscatter magnitude, and 3×3 neighborhood mean/std statistics.
   - **Sentinel-2 (`15` features):** All 9 optical bands plus `NDWI`, `MNDWI`, `NDVI`, and 3×3 local means for Green, NIR, and SWIR1.

2. **Leakage-Free Feature Scaling**
   - Fitted `StandardScaler` **strictly on training pixels** (`scaler.fit_transform(X_tr)`), then applied the saved statistics to validation pixels (`scaler.transform(X_va)`).
   - Verified post-scaling training mean magnitude near zero (`2.98e-08` for S1, `3.27e-08` for S2).

3. **Hyperparameter Tuning (`val` Split)**
   - Evaluated both linear (`LinearSVC`) and non-linear RBF (`SVC`) kernels across `C ∈ {0.1, 0.5, 1.0, 5.0}` and `class_weight ∈ {None, 'balanced'}`.
   - Selected **`SVC(kernel='rbf', C=0.1, gamma='scale', class_weight=None)`** as the best validation model for both sensors.

---

## Validation Results Comparison

| Sensor | Best Kernel & Params | Accuracy | Precision | Recall | F1 Score | IoU | ROC-AUC | Model Size | Scaler Size |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | `rbf`, `C=0.1`, `gamma=scale` | 0.7463 | 0.5129 | 0.8105 | **0.6283** | **0.4580** | 0.8282 | 0.22 MB | 0.65 KB |
| **Sentinel-2 (Optical)** | `rbf`, `C=0.1`, `gamma=scale` | **0.8401** | 0.5123 | 0.7031 | 0.5927 | 0.4212 | **0.8643** | 0.32 MB | 0.80 KB |

### Key Observations
- **Feature scaling is essential for SVMs:** Distance-based RBF kernels and L2-regularized linear margins depend heavily on unit-variance features across SAR backscatter ratios and optical reflectance bands.
- **Linear vs. RBF kernels:** Non-linear `RBF (C=0.1)` outperformed `LinearSVC` on both Sentinel-1 (`F1 0.6283` vs `0.6219`) and Sentinel-2 (`F1 0.5927` vs `0.5732`), while keeping stronger regularization (`C=0.1`) avoided overfitting noisy pixels (`C=5.0` dropped val F1 on both sensors).
- **Sentinel-1 vs. Sentinel-2:** Sentinel-1 achieved higher validation flood F1 (`0.6283`) and recall (`0.8105`), whereas Sentinel-2 achieved higher overall accuracy (`0.8401`) and ROC-AUC (`0.8643`).

### Visual Results
- [`plots/svm_confusion_and_roc.png`](./plots/svm_confusion_and_roc.png) — Validation confusion matrices and ROC curves for Sentinel-1 and Sentinel-2.
- [`plots/svm_metrics_comparison.png`](./plots/svm_metrics_comparison.png) — Side-by-side metric comparison chart.
- [`plots/svm_qualitative_overlays.png`](./plots/svm_qualitative_overlays.png) — Qualitative flood prediction overlays on unseen validation tiles (`EMSR275` & `EMSR292`).

---

## Workspace Contents

- [`svm_baseline.ipynb`](./svm_baseline.ipynb) — End-to-end executed Jupyter notebook for Sentinel-1 and Sentinel-2 SVM training, scaling, tuning, and validation analysis.
- [`splits.csv`](./splits.csv) — Leakage-free event-based train/val/test split manifest (`24,277` tiles across `60` events).
- [`svm_tuning_results.csv`](./svm_tuning_results.csv) — Full validation metrics across all tested linear and RBF SVM configurations.
- [`svm_validation_comparison.csv`](./svm_validation_comparison.csv) — Best Sentinel-1 vs. Sentinel-2 validation summary.
- [`models/`](./models/) — Saved SVM models and train-fitted `StandardScaler` artifacts (`svm_sentinel1.joblib`, `scaler_sentinel1.joblib`, `svm_sentinel2.joblib`, `scaler_sentinel2.joblib`).
- [`plots/`](./plots/) — Validation plots and qualitative prediction overlays.
- [`flood_mapping.ipynb`](./flood_mapping.ipynb) — Initial workspace setup notebook from Issue `#1`.
