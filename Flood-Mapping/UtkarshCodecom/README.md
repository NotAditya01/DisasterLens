# FloodMapper Workspace - UtkarshCodecom

## Planned Approach
1. **Check the data:** look at the Sentinel-1 and Sentinel-2 tiles and their masks, and find anything that could mislead a model (nodata, class balance, repeated scenes).
2. **Simple baseline:** separate water from land with a threshold on a single band, so there is a score to beat.
3. **Segmentation model:** train a small U-Net on Sentinel-1 first, because radar also works through clouds.
4. **Evaluate:** split train and test by flood event and report IoU, precision and recall, with prediction maps next to the real masks.

## Dataset Source
Using the dataset documented in `Flood-Mapping/README.md`:
- **Kaggle:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo - Flood Dataset](https://zenodo.org/records/12748983)

No raw datasets or model weights are stored in this repository.

## Dataset Exploration (Issue #41)
Notebook: [`flood_mapping.ipynb`](flood_mapping.ipynb). It uses the metadata and masks of **all 24,277 tiles**, plus a sample of 80 Sentinel-1 and 60 Sentinel-2 images spread over the flood events.

| | Sentinel-1 | Sentinel-2 |
|---|---|---|
| Tiles | 21,602 | 2,675 |
| Flood activations | 47 | 29 |
| Image format | 2 bands, 128x128, `float32` | 9 bands, 128x128, `float64` |
| Mask format | `uint8`, values 0 to 5 | `int32`, values 0 to 5 |
| Water share of all pixels | 29.3% | 27.6% |
| Median water per tile | 11.7% | 14.1% |
| Image more than 48 h from the flood map | 53% | 9% |

Main observations:
- **Water is every mask value above 0**, as in the authors' own code. Using only value 1 would label 29% of the Sentinel-1 water and 18% of the Sentinel-2 water as land.
- **There are no dry tiles.** The driest has 1% water, so this dataset cannot show false alarms on dry land.
- **Splits should be by flood event.** The five largest activations hold 42% of the Sentinel-1 tiles and 61% of the Sentinel-2 tiles.
- **Sentinel-1 masks are probably noisier**, because of the time gap between image and flood map.
- **A single band is a fair baseline.** On my sample, the radar bands separate water from land with a median AUC of 0.86, and Sentinel-2 band 8 with 0.94. The visible bands are unreliable.

To rerun: install `rasterio numpy pandas matplotlib`, unzip the Zenodo dataset and set `FLOOD_DATA_DIR` to its `Dataset` folder.

The notebook and this summary were written with help from Claude.

## Random Forest Baseline (Issue #98)
Notebook: [`random_forest.ipynb`](random_forest.ipynb). Saved models: [`models/`](models).

- **Splits:** event-based train / val split from `../PRAVIN-952006/splits.csv` (Issue #83). The test split is not used.
- **Target:** flood is **mask value 1 only**. Every other value (0 and 2 to 5) counts as not flood, and mask 99 and non-finite pixels are dropped. An earlier version of this notebook treated every value above 0 as water; the reviewer asked for flood only, so the models were retrained and the scores below replace the old ones.
- **Sampling:** per sensor, 600 train and 200 validation tiles (taking turns between flood events), 200 random pixels per tile. Only part of the dataset's images were downloaded (about 630 train and 210 validation tiles per sensor), so the tiles are sampled from those. With the full dataset the sample, and the scores, would differ. Flood is 15.5% (Sentinel-1) and 25.2% (Sentinel-2) of the train pixels, but only 4.6% and 6.8% of the validation pixels.
- **Features:** the raw band values of one pixel (2 for Sentinel-1, 9 for Sentinel-2).
- **Tuning:** `max_depth`, `min_samples_leaf` and `class_weight` chosen by flood IoU on validation (60 trees).

| Validation (flood class) | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| Sentinel-1 (`class_weight="balanced"`) | 0.174 | 0.296 | 0.188 | 0.695 |
| Sentinel-2 (no class weight) | 0.284 | 0.443 | 0.468 | 0.420 |

For reference, predicting "no flood" everywhere gets 95.4% (Sentinel-1) and 93.2% (Sentinel-2) accuracy, so accuracy is not a useful score here.

The two sensors are scored on different tiles and events, so the comparison is not exact.

**What the results show** (from the notebook output and the prediction maps in section 5):
- With flood as the only target, both scores fall a lot compared with the "any water" target (Sentinel-1 IoU 0.616 to 0.174, Sentinel-2 0.514 to 0.284), and Sentinel-2 now scores higher than Sentinel-1.
- `class_weight` matters in opposite directions. Sentinel-1 needs `"balanced"` (IoU 0.17, against 0.01 to 0.03 without it, where it almost never predicts flood). Sentinel-2 is better without it (0.28, against 0.24 to 0.26 with it).
- Sentinel-1 finds most flood pixels (recall 0.70) but only 19% of its flood predictions are right. On the sample tiles it also marks a river as flood where the true flood mask is empty.
- Sentinel-2 flood masks are mostly thin lines of a pixel or two. On the sample tiles the model predicts almost no flood and misses them.

To rerun: install `rasterio numpy pandas matplotlib scikit-learn joblib`, set `FLOOD_DATA_DIR` to the dataset's `Dataset` folder and run the notebook from this folder.

The code and this section were drafted with Claude.

## SVM Baseline (Issue #113)
Notebook: [`svm.ipynb`](svm.ipynb). Saved models and scalers: [`models/`](models) (`svm_*.joblib` and `scaler_*.joblib`; use the scaler first, then the SVM).

- **Same data as the Random Forest:** the same event-based train / val split, the same 600 train and 200 validation tiles per sensor, 200 random pixels per tile, and the same target (**flood = mask value 1 only**). The test split is dropped as soon as the split file is read.
- **Scaling:** one `StandardScaler` per sensor, **fitted on the train pixels only**. Validation pixels are only transformed with the train mean and standard deviation, so nothing from validation leaks in.
- **Model:** `SVC` with an RBF kernel, trained on a random 40,000-pixel subset of the 120,000 train pixels, because the RBF kernel gets slow on large samples.
- **Tuning:** 12 settings per sensor (`C` in 0.5, 2, 8; `gamma` in `"scale"`, 0.5; `class_weight` in none, `"balanced"`), chosen by flood IoU on validation. For Sentinel-1 `"scale"` is the same value as 0.5 (two bands), so those settings give the same result. The best `C` was the smallest one tried (0.5), so a smaller `C` might do slightly better.

| Validation (flood class) | Best settings | IoU | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Sentinel-1 SVM | C 0.5, gamma 0.5, balanced | 0.177 | 0.300 | 0.192 | 0.687 |
| Sentinel-2 SVM | C 0.5, gamma scale, no weights | 0.289 | 0.448 | 0.488 | 0.414 |
| Sentinel-1 Random Forest | (Issue #98) | 0.174 | 0.296 | 0.188 | 0.695 |
| Sentinel-2 Random Forest | (Issue #98) | 0.284 | 0.443 | 0.468 | 0.420 |

Flood is only 4.6% (Sentinel-1) and 6.8% (Sentinel-2) of the validation pixels, so predicting "no flood" everywhere scores 95.4% and 93.2% accuracy with IoU 0.

**What the results show** (from the notebook output):
- The SVM and the Random Forest are very close on both sensors (IoU 0.177 against 0.174, and 0.289 against 0.284).
- `class_weight` matters a lot for Sentinel-1: with `"balanced"` the IoU is about 0.18, without it about 0.01, because the model then almost never predicts flood. For Sentinel-2 the unweighted model is the best (0.29, against 0.19 to 0.25 with `"balanced"`).
- `C` and `gamma` changed the scores much less than `class_weight` did.

**My observations:**
Sentinel-2 scored better than Sentinel-1 (IoU 0.289 against 0.177). The SVM was slightly better than my Random Forest on both sensors (0.177 against 0.174, and 0.289 against 0.284), but the difference is small. Class weight mattered most: for Sentinel-1 "balanced" took the IoU from about 0.01 to 0.18, while for Sentinel-2 the plain model was best. The predictions miss some flooded areas and mark some dry areas as flood, probably because each pixel is judged alone without its neighbours. This follows my Random Forest project (Issue #98), which inspired me to try SVM on the same problem too.

To rerun: install `rasterio numpy pandas matplotlib scikit-learn joblib`, set `FLOOD_DATA_DIR` to the dataset's `Dataset` folder and run `svm.ipynb` from this folder (about 10 minutes).

The code and this section were drafted with Claude; the observations are my own.
