# FloodMapper Workspace — `s4meer-dev`

**Contributor:** Sameer ([@s4meer-dev](https://github.com/s4meer-dev))  
**Issue:** `#1` — Create Individual Contributor Workspace for FloodMapper

## Dataset Sources

All experiments use the **STURM-Flood** Sentinel-1 / Sentinel-2 flood mapping dataset referenced in [`Flood-Mapping/README.md`](../README.md):

- **Kaggle Mirror:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo – STURM-Flood Dataset](https://zenodo.org/records/12748983)

> Note: Raw satellite imagery, derived splits, and trained model weights are stored locally outside Git (`Flood-Mapping/s4meer-dev/` holds only notebooks and documentation).

## Planned Approach

1. **Exploratory Data Analysis & Preprocessing**
   - Inspect tile dimensions, missing/nodata masks, class imbalance (flood vs. non-flood pixels), and sensor band distributions for Sentinel-1 (SAR VV/VH) and Sentinel-2 (multispectral bands + NDWI).
   - Handle nodata masks consistently before pixel sampling or patch extraction.

2. **Leakage-Free Event-Based Splits**
   - Group tiles by flood event / region ID before creating train, validation, and test splits so overlapping or adjacent patches from the same flood event stay in a single split.

3. **Traditional ML Baselines (Random Forest & SVM)**
   - Sample balanced training pixels separately for Sentinel-1 and Sentinel-2.
   - Tune hyperparameters (`n_estimators`, `max_depth`, `class_weight`, `C`/kernel) strictly on the validation split.

4. **Deep Learning Segmentation (U-Net)**
   - Train a U-Net segmentation baseline on normalized multi-band patches using combined Binary Cross-Entropy + Dice loss to handle flood-pixel sparsity.

5. **Evaluation & Error Analysis**
   - Compare models on **IoU (Jaccard Index)**, **F1 / Dice Score**, **Precision**, **Recall**, and confusion matrices on held-out validation/test events, alongside qualitative overlay plots of ground-truth vs. predicted flood masks.

## Workspace Contents

- [`flood_mapping.ipynb`](./flood_mapping.ipynb) — Starter Jupyter notebook structured for data inspection, event-based splitting, baseline modeling, and metric evaluation.
