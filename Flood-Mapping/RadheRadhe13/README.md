# FloodMapper — RadheRadhe13

## Goal
Build and evaluate machine learning and deep learning models to detect and segment flooded regions from multi-sensor satellite imagery using the STURM-Flood dataset (128×128 tiles at 10 m resolution from Sentinel-1 SAR and Sentinel-2 optical sensors, paired with binary water masks).

## Planned Approach

### 1. Exploratory Data Analysis (EDA)
- Inspect Sentinel-1 (VV, VH) and Sentinel-2 band distributions, value ranges, and missing/corrupted pixels.
- Quantify class imbalance (flooded vs. non-flooded pixels) across tiles and flood events.
- Visualize sample RGB/false-color optical tiles, SAR backscatter tiles, and corresponding ground-truth water masks side by side.

### 2. Preprocessing & Data Splitting
- **Sentinel-1 (SAR):** Convert backscatter intensity to decibels (dB), clip extreme outliers, and apply per-band normalization.
- **Sentinel-2 (Optical):** Extract water-sensitive bands (Green, NIR, SWIR) and compute spectral indices—NDWI and MNDWI—as engineered features.
- **Event-Based Split:** Partition train, validation, and test sets **by flood event** rather than randomly across tiles to prevent spatial data leakage and test generalization to unseen floods.

### 3. Classical ML Baselines (Random Forest & SVM)
- Extract pixel-level and local neighborhood features (band values, VV/VH ratio, NDWI/MNDWI) on a stratified sample of pixels.
- Train **Random Forest** and **Support Vector Machine (SVM)** classifiers to establish interpretable classical benchmarks before moving to deep learning.

### 4. Deep Learning Segmentation
- Implement a **U-Net** architecture for end-to-end pixel-wise flood segmentation, starting with Sentinel-1 SAR (cloud-penetrating) and optionally comparing against fused Sentinel-1 + Sentinel-2 inputs.
- **Loss Function:** Combined Binary Cross-Entropy (BCE) + Dice Loss to handle severe class imbalance.
- **Data Augmentation:** Random horizontal/vertical flips and 90° rotations to improve spatial invariance.
- **Iteration:** Optionally benchmark a U-Net with a pretrained encoder backbone (e.g., ResNet34) against the baseline U-Net.

### 5. Evaluation & Error Analysis
- Track **IoU (Intersection over Union)**, **F1-Score (Dice)**, **Precision**, and **Recall** specifically on the flooded/water class.
- Compare classical ML baselines against U-Net performance on the held-out flood events.
- Overlay predicted masks on satellite imagery to inspect failure modes such as radar shadows, urban layover, cloud cover, and permanent water bodies.

## Files
- `flood_mapping.ipynb` — Main notebook covering EDA, preprocessing, baseline models, U-Net training, and evaluation.
- Raw datasets and trained model weights are excluded from version control and loaded locally from the sources below.

## Dataset Source
- **Kaggle:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo – STURM-Flood Dataset](https://zenodo.org/records/12748983)


## Dataset Exploration & Key Findings (Issue #2)
- **Structure:** Organized under `Dataset/` into `Sentinel1/` (`S1/` and `Floodmaps/` with 21,602 GeoTIFFs each) and `Sentinel2/` (`S2/` and `Floodmaps/` with 2,675 GeoTIFFs each), accompanied by `Sentinel1_metadata.csv` and `Sentinel2_metadata.csv`.
- **Sensor Availability:** Sentinel-1 has ~8× more tiles than Sentinel-2 because SAR penetrates cloud cover during flood events.
- **Image & Mask Properties:**
  - Sentinel-1: `<bands>` bands, `128×128` pixels, dtype `<dtype>`, value range `<min>` to `<max>`.
  - Sentinel-2: `<bands>` bands, `128×128` pixels, dtype `<dtype>`, value range `<min>` to `<max>`.
  - Flood Masks: Single-band binary masks (`0` = non-flooded, `1` = flooded/water).
- **Class Imbalance:** Across 100 sampled Sentinel-1 masks, flooded pixels represent `<X>%` of valid pixels vs. `<Y>%` non-flooded, confirming the need for imbalance-aware losses (BCE + Dice) and IoU/F1 evaluation metrics.
- **Visual Observations:** Flooded regions appear dark in Sentinel-1 VV backscatter due to specular reflection and align well with the ground-truth flood masks in both SAR and optical visualizations.
