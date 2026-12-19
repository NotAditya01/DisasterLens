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
- **Sampling:** per sensor, 600 train and 200 validation tiles (taking turns between flood events), 200 random pixels per tile. Water is any mask value above 0; mask 99 and non-finite pixels are dropped. Only part of the dataset's images were downloaded (about 630 train and 210 validation tiles per sensor), so the tiles are sampled from those. With the full dataset the sample, and the scores, would differ.
- **Features:** the raw band values of one pixel (2 for Sentinel-1, 9 for Sentinel-2).
- **Tuning:** `max_depth`, `min_samples_leaf` and `class_weight` chosen by water IoU on validation (60 trees).

| Validation (water class) | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| Sentinel-1 | 0.616 | 0.762 | 0.818 | 0.713 |
| Sentinel-2 | 0.514 | 0.679 | 0.679 | 0.678 |

The two sensors are scored on different tiles and events, so the comparison is not exact.

**What I observed:**
- radar did better, water is less clear in optical images
- it makes one ml model better while make worse other
- it misses thin rivers and marks dark fields as water

To rerun: install `rasterio numpy pandas matplotlib scikit-learn joblib`, set `FLOOD_DATA_DIR` to the dataset's `Dataset` folder and run the notebook from this folder.

The code and this section were drafted with Claude; the observations are my own.
