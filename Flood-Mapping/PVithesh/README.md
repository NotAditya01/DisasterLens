# FloodMapper Workspace — PVithesh

## Overview
This workspace contains my experiments and notebooks for the **DisasterLens — FloodMapper** module, focused on detecting and mapping flooded regions from Sentinel-1 SAR satellite imagery using classical Machine Learning baselines and Deep Learning segmentation models.

## Dataset Sources
All experiments use the official FloodMapper dataset without committing raw rasters or model weights to the repository:

- **Kaggle Mirror:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo — Flood Dataset (Record 12748983)](https://zenodo.org/records/12748983)

## Planned Approach
1. **Exploratory Data & Geospatial Inspection:** Load Sentinel-1 GeoTIFF tiles and corresponding flood masks using `rasterio` and `numpy` to inspect band count, spatial dimensions, CRS metadata, NaN/no-data pixels, and class imbalance.
2. **Preprocessing & Feature Engineering:** Normalize SAR backscatter bands (VV/VH), handle missing/invalid values cleanly, and derive pixel/neighborhood features (e.g., VV/VH ratio, difference, and local spatial statistics) to separate permanent water and radar shadows from active flooding.
3. **Classical ML Baseline (Random Forest / SVM):** Train a pixel-level Random Forest classifier with stratified / scene-aware train-validation splits to establish a reproducible benchmark before moving to deeper models.
4. **Deep Learning Segmentation (U-Net):** Train an encoder-decoder segmentation model on multi-channel image patches to capture broader spatial context across riverbanks and floodplains.
5. **Evaluation & Visualization:** Track IoU (Jaccard), Dice / F1-score, Precision, Recall, and confusion matrices, alongside side-by-side plots of SAR inputs, ground-truth masks, and predicted flood overlays.

## Workspace Contents
- `flood_mapping.ipynb` — Starter notebook for dataset loading, geospatial inspection, class-distribution analysis, and visualization.
- `README.md` — Approach documentation and dataset references.

## Repository Hygiene
- Raw satellite imagery, large datasets, and trained model checkpoints are excluded from version control.
