# FloodMapper Workspace - NotAditya01

## STURM-Flood Exploration (Issue #41)
Explored the STURM-Flood dataset from Zenodo (12748983) locally with `rasterio` and `matplotlib` in `flood_mapping.ipynb`.

What I found from the metadata and sampled GeoTIFFs (with `nodata=99` excluded before calculating mask class percentages):
- Sentinel-1 has 21,602 paired chips (S1 + Floodmaps) across 19 UTM zones, mostly riverine floods (15,487) and flash floods (5,709).
- Sentinel-2 has 2,675 paired chips (S2 + Floodmaps) across 16 UTM zones, mostly flash floods (1,697) and riverine floods (807).
- All sampled chips are 128x128. Sentinel-1 images are 2-band `float32` (`nodata=0.0`) and Sentinel-2 images are 9-band `float64` (`nodata=None`).
- Flood masks are single-band 128x128 (`uint8` for S1, `int32` for S2) with `nodata=99.0` and discrete classes (`0, 1, 2, 3, 4, 5`).
- Across 51 Sentinel-1 and 51 Sentinel-2 masks sampled across the dataset, class 0 makes up most valid pixels (81.30% in S1, 73.26% in S2). Class 1 varies widely across chips rather than sitting in a fixed 1.3% to 5.6% range: the per-chip median is 2.39% for S1 and 3.61% for S2, while the mean is 14.08% for S1 (0.00% to 100.00%, with 13 of 51 chips having 0% class 1) and 20.72% for S2 (0.01% to 87.22%). Weighted or dice/iou loss will matter during training.

## Planned Approach
1. Preprocess S1 and S2 bands separately and mask out `nodata=99` pixels before computing metrics or training.
2. Start with a simple CNN baseline for flood vs non-flood segmentation.
3. Move to a U-Net style segmentation model and track IoU, Dice, and F1.
4. Plot predictions next to ground truth masks to inspect false positives.

No raw datasets are stored here.

## Mapping floods with Random Forests (#98)

I trained one model for Sentinel-1 radar images and another for Sentinel-2 optical images. The biggest change came from checking how each radar pixel compared with its neighbours. On the same 42 validation tiles, the model caught 351 more flooded pixels and made 2,368 fewer false alarms.

### Run the notebook

1. Download [Dataset.zip](https://zenodo.org/records/12748983) and unzip it outside the repo.
2. Set `STURM_FLOOD_DIR` to the `Dataset` folder that contains `Sentinel1` and `Sentinel2`.
3. Open [random_forest.ipynb](random_forest.ipynb) in this folder and run all cells. This trains both models, saves them and checks that the saved copies give the same counts.

I used Python 3.12 with NumPy 2.5.5, rasterio 1.5.2, SciPy 1.18.1, scikit-learn 1.10.0 and joblib 1.6.0.

### How I picked the samples

I reused Mansi's (`mansisaoji`) [event split from #96](../mansisaoji/splits.csv) directly. The notebook checks that each flood event stays in one split across both sensors. I left the test images untouched.

Some events have thousands of tiles. To keep them from dominating the results, I picked up to three tiles per event for each sensor using seed 98. I sampled up to 512 pixels per training tile and kept every usable pixel on the selected validation tiles.

I treated mask code 1 as flooded and 0 as background. I skipped codes 2 to 5 and 99, along with pixels where any band had a missing or invalid reading.

### What the models used

For radar, I started with both bands and their 5 by 5 averages. I then subtracted the average around each pixel from its reading in each band. I tried this with squares 5, 15 and 41 pixels wide, giving the model six extra values per pixel. For optical images, I used all nine bands in file order.

Each forest has 48 trees with at least eight training samples per leaf. I chose the settings that gave the best overlap between predicted and labelled flood areas on validation tiles. The table calls this overlap IoU. [All 636 results](validation.csv) include the probability cutoff used to flag a pixel as flooded.

| Sensor | Train pixels | Validation pixels | Depth | Weight | Cutoff | Precision | Recall | F1 | IoU |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Sentinel-1 | 30,720 | 602,963 | 8 | uniform | 0.475 | 0.344 | 0.292 | 0.315 | 0.187 |
| Sentinel-2 | 24,064 | 184,128 | 10 | balanced | 0.700 | 0.835 | 0.491 | 0.619 | 0.448 |

### Where the radar model still struggles

The radar model found 5,426 of 18,605 flooded pixels. It still missed about 71% of them, even though its F1 score rose from 0.279 to 0.315.

I also checked how much of that gain came from tuning alone. With the same settings to choose from, the original inputs scored 0.288. The five radar features from [#101](https://github.com/opencodeiiita/DisasterLens/pull/101) scored 0.265 on my samples. I only compared the inputs here. That PR uses a different split and counts all positive mask codes except missing data as water.

I used these validation tiles to choose the settings, so scores on new events could be lower. The 12 optical tiles also cover a different mix of events, which makes it hard to compare the sensors directly.

### Use the saved models

Each file stores the forest under `model` and its probability threshold under `cutoff`. For radar, use `radar_features(bands, 'contrast')` from the notebook first. Arrange the inputs in `X` with one row per usable pixel, then use `model.predict_proba(X)[:, 1] > cutoff` to flag flooded pixels.

## Mapping floods with U-Nets (#124)

I built two U-Net models, one for Sentinel-1 radar (2 input bands) and one for Sentinel-2 optical (9 input bands). Each takes a 128 by 128 chip and returns one flood probability per pixel. I reuse the same event split and tile sampling as the random forest work.

### Setup

The U-Net has four down blocks and four up blocks with 16 base filters, batch norm and ReLU, and a final 1 by 1 convolution for the single output. The decoder upsamples with bilinear interpolation followed by a 1 by 1 convolution instead of transposed convolutions, which keeps the output free of checkerboard artefacts, and I add a light Dropout2d(0.1) on the deepest encoder features and the bottleneck. Each model has about 1.81 million parameters and the checkpoints are around 7.3 MB. I train with AdamW at a learning rate of 0.0008 and weight decay 0.0001, a cosine schedule, gradient clipping at 1.0, a batch size of 8 and 40 epochs. I fix seed 98, standardise each band with the training pixel statistics only, and apply random flips and 90 degree rotations on training chips.

### Loss and NoData

Following review feedback, mask code 1 is flood (positive), classes 0 and 2 through 5 are non-flood (negative), and only class 99 is ignored as NoData, along with pixels where any input band is non-finite. The loss mixes positive-weighted binary cross entropy (pos_weight 2.0) with a soft Dice term at 0.5 each, both weighted by the valid mask. A unit test checks the mapping on all codes 0 through 5 and 99, then perturbs logits at class 99 pixels and confirms the loss change and gradient there are exactly zero.

In the sampled tiles the masks never carried class 99. Codes 2 through 5 are now counted as non-flood pixels (53,582 train and 85,165 validation for Sentinel-1, 32,478 train and 12,353 validation for Sentinel-2). The only ignored pixels in the run were 128 band gaps in the Sentinel-2 validation chips.

### Split

I read Mansi's [splits.csv](../mansisaoji/splits.csv), sample up to three tiles per event with seed 98, and assert every event sits in one split. That gives 60 train (983,040 valid pixels, 23.72% flood) and 42 validation chips (688,128 valid pixels, 2.70% flood) for Sentinel-1, and 47 train (770,048 valid pixels, 22.46% flood) and 12 validation chips (196,480 valid pixels, 4.82% flood) for Sentinel-2. The test events are never loaded.

### Results against the random forest

The table uses the 0.50 cutoff. For reference, the random forest numbers from #98 (IoU 0.187 and F1 0.315 on Sentinel-1, IoU 0.448 and F1 0.619 on Sentinel-2) were computed on these same tiles with codes 2 through 5 ignored, whereas the U-Net numbers below include codes 2 through 5 as non-flood.

| Sensor | Accuracy | P | R | Specificity | F1 | IoU | ROC-AUC | PR-AUC | RF F1 (#98) | RF IoU (#98) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sentinel-1 | 0.823 | 0.084 | 0.556 | 0.831 | 0.145 | 0.078 | 0.721 | 0.056 | 0.315 | 0.187 |
| Sentinel-2 | 0.967 | 0.715 | 0.511 | 0.990 | 0.596 | 0.425 | 0.700 | 0.441 | 0.619 | 0.448 |

Sweeping the cutoff on validation only gave 0.525 for both sensors. At 0.525, Sentinel-1 scores accuracy 0.832, precision 0.084, recall 0.529, specificity 0.840, F1 0.146 and IoU 0.079 (best epoch 10). Sentinel-2 scores accuracy 0.968, precision 0.749, recall 0.504, specificity 0.991, F1 0.602 and IoU 0.431 (best epoch 6). The tuned cutoff was chosen on validation and the test set stayed untouched.

Counting codes 2 through 5 as non-flood lowered Sentinel-1 precision sharply (IoU 0.078 at 0.50) because dark permanent water and other non-flood radar regions in those 85,165 validation pixels now count as false positives; you can see that in the third chip of the Sentinel-1 prediction gallery. Sentinel-2 held up closely at F1 0.602 and IoU 0.431. ROC-AUC and PR-AUC are computed on valid pixels only; the random forest rows leave those blank because only P, R, F1 and IoU were saved.

The per-epoch history is in [unet_training_history.csv](unet_training_history.csv) and the full comparison is in [unet_validation_comparison.csv](unet_validation_comparison.csv). The loss and validation curves are in [unet_sentinel1_curves.png](unet_sentinel1_curves.png) and [unet_sentinel2_curves.png](unet_sentinel2_curves.png), the RF versus U-Net bars are in [unet_vs_rf_comparison.png](unet_vs_rf_comparison.png), and the prediction galleries are in [unet_sentinel1_predictions.png](unet_sentinel1_predictions.png) and [unet_sentinel2_predictions.png](unet_sentinel2_predictions.png).

### Run it

Set `STURM_FLOOD_DIR` to the unzipped `Dataset` folder and run all cells in [unet_flood_mapping.ipynb](unet_flood_mapping.ipynb). The best checkpoints land in `unet_sentinel1_best.pt` and `unet_sentinel2_best.pt`.
