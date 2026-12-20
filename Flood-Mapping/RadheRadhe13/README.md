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

## Event-Based Dataset Splitting (Issue #3)
- **Methodology:** 
INITIAL:
create a Hashmap with the key as ems_code(which is a signifier of the event) and greedily allot events to Train(70%), Validation(15%) and Test(15%). We do this because a naive event wise splitting may result in majority tiles being allotted to a single split(such as Test) due to the presence of a large event(event with majority tiles).
POST OBSERVATION:
A simple greedy split by total tile count hit a near-exact 70:15:15 image ratio, but skewed the validation water percentage and left very few Sentinel-2 tiles in `val` and `test`. To address this, per-event statistics (tile counts, sensor counts, and valid/water pixels excluding NoData `99`) were precomputed across all 60 unique flood events.
**Reproducible Split Assignment:** Using a fixed random seed (`np.random.default_rng(42)`), 5,000 shuffled event-level assignments were evaluated with a weighted objective prioritizing:
  1. **Image ratio** close to `70:15:15` (weight `3.0`)
  2. **Water percentage** aligned with the dataset-wide average (weight `1.5`)
  3. **Sentinel-2 distribution** balanced across splits (weight `0.5`)
**Cross-Sensor Integrity:** Because assignments are made strictly at the `event_id` level before mapping back to individual tiles, all Sentinel-1 images, Sentinel-2 images, and flood masks from the same disaster remain in the same split.
**Small Go Through:** First dataset table is built using dataframe and then creating a Hashmap by grouping on the basis of event_id. Then greedily allotting events to splits on the basis of their current count of events.(while keeping track of their target counts). Check event overlap as well by checking if the sets are disjoint. 
But then summary tables produced were skewed wrt Sentinel 2 and water%. Thus a need to compute these two before allocation, and getting them as a basis for allocation was produced. 
Therefore, now water pixels of each event is precomputed first(Sentinel 1 and Sentinel 2 distinction was already done), and then both are used, along with 70-15-15 even split as a basis for splitting. 
### Verification & Deliverables
- **Zero Event Leakage:** Verified via set-disjointness assertions (`set.isdisjoint()`) that `train`, `val`, and `test` share **0 overlapping `event_id`s**.
- **Output File:** Saved reproducible split assignments to `splits.csv` with columns `image_id`, `sensor`, `event_id`, and `split`.
### Split Summary
*(Water percentages are computed over valid pixels only, excluding NoData = `99`.)*

| Split | Events | Total Images | Sentinel-1 | Sentinel-2 | Share (%) | Water (%) [excl. NoData=99] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 32 | 17,138 | 15,275 | 1,863 | 70.59% | 21.75% |
| `val` | 12 | 3,553 | 3,144 | 409 | 14.64% | 14.66% |
| `test` | 16 | 3,586 | 3,183 | 403 | 14.77% | 23.58% |
### Key Observations
- Enforcing event-level separation prevents spatial data leakage across neighboring tiles and across sensor modalities (SAR and optical) from the same flood event.
- Balancing water pixel ratios and sensor counts alongside total image counts keeps `train`, `val`, and `test` close to the target 70:15:15 ratio while maintaining healthy Sentinel-2 coverage (~400 tiles each in `val` and `test`) and realistic water distributions across all three splits.

## Random Forest Baseline (Issue #4)

### Approach & Sampling 
So basically we train two separate Random Forest models; one on data from Sentinel 1 and the other on data from Sentinel 2. This is purely because both of them have different input features of the data(S1-radar, S2-optical) and for Random Forests to work properly, input features must be defined. We sample pixels from the tiles(using all of them would be too RAM exhaustive) because Random Forests runs on Tabular data, in this case DataFrames, and we use pixels to create rows(excluding outliers and any NaN’s). The pixels are sampled from tiles according to previously done data splits. 

After sampling and visualising the data, a drawback emerged on observation- 
in the pixels being sampled from a tile, each pixels only represents its band values, and no information about the neighbouring tiles. Since in flood mapping, water forms contiguous regions, ignoring this neighbouring space would result in high cases of catching interference noise and isolated dark shadows(seen as water pixels). Along with this, a high amount of data is discarded, and many times pixels with water would not be samples in tiles. To prevent his, we use- 

A) instead of pure random sampling, explicitly sample up to K water pixels and K land pixels from every tile that contains water. That guarantees rare water pixels aren't skipped in mostly-dry tiles.

B) Before sampling pixels, run a 3×3 moving average over each band using scipy.ndimage.uniform_filter. Append those smoothed values as extra columns for each pixel. That gives every pixel a small "window" of its neighbors and directly reduces interference data. 

### Validation Comparison
Now that sampling is done, the train and val sets are defined(val set is strictly used for fine tuning), and training and fine-tuning on the basis of validation data is done. 
For fine-tuning, F1 is used as the metric, as calculating the decision threshold may result in a Precision-Recall Tradeoff, and only selecting one metric would be detrimental to further tuning. Accuracy is also not used, as water is minority, and the model may predict land and get considerable accuracy as well. Thus F1 as the Harmonic Mean of the 2 is used, the higher the better. 
Max depth and minimum sample leaves are also tuned, as Random Forests would cause heavy overfitting at times as well. 
Tuned `n_estimators`, `max_depth`, `min_samples_leaf`, and `class_weight` on `val` using F1-score as the selection metric.

| Sensor | `n_estimators` | `max_depth` | `min_samples_leaf` | `class_weight` | Accuracy | Precision | Recall | F1 | IoU | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Sentinel-1 (SAR) | 100 | 10 | 10 | `balanced` | 0.7613 | 0.3596 | 0.6731 | 0.4687 | 0.3061 | 3.23 MB |
| Sentinel-2 (Optical) | 100 | 10 | 10 | `None` | 0.8224 | 0.4122 | 0.7650 | 0.5358 | 0.3659 | 2.96 MB |

### Observations & Trade-offs
- **Optical vs. SAR:** Sentinel-2 outperformed Sentinel-1 on all metrics (`F1: 0.5358` vs `0.4687`), as multispectral bands separate water more cleanly than SAR backscatter, though S1 remains necessary under cloud cover.
- **Regularization:** Shallower trees (`max_depth=10`, `min_samples_leaf=10`) generalized better to unseen validation flood events than deeper trees and kept saved `.joblib` models compact.
- **Limitations:** Even with `3×3` local means, pixel-level Random Forests lack broader spatial context, leading to high Recall (`0.67–0.77`) but lower Precision (`0.36–0.41`) due to false positives. This motivates moving to a spatial segmentation model (U-Net) next.
