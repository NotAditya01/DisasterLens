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

## Random Forest baseline (#98)

Run [random_forest.ipynb](random_forest.ipynb) from this directory. Extract [Dataset.zip](https://zenodo.org/records/12748983) outside the repo and set `STURM_FLOOD_DIR` to the extracted `Dataset` directory containing `Sentinel1` and `Sentinel2`. I used Python 3.12 with NumPy 2.5.5, rasterio 1.5.2, SciPy 1.18.1, scikit-learn 1.10.0 and joblib 1.6.0.

I used the [event split merged in #96](../mansisaoji/splits.csv). The notebook checks that every event belongs to one split across both sensors. With seed 98, I sampled up to three tiles per event per sensor and up to 512 training pixels per tile. This limits the influence of events with thousands of tiles. I kept every eligible validation pixel in the sampled tiles. The target is mask 1 versus 0. I skipped codes 2–5 and 99, masked bands and nonfinite values. No test tiles were read.

For Sentinel-1 I used both bands followed by their 5×5 local means to smooth radar speckle. For Sentinel-2 I used the nine bands in file order. Each forest has 48 trees and at least eight training samples per leaf. I picked the highest validation intersection over union (IoU) across two depths, two class weighting options and three probability cutoffs. [All 24 results](validation.csv) include the confusion counts.

| Sensor | Train pixels | Validation pixels | Depth | Precision | Recall | F1 | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sentinel-1 | 30,720 | 602,963 | 6 | 0.285 | 0.273 | 0.279 | 0.162 |
| Sentinel-2 | 24,064 | 184,128 | 10 | 0.835 | 0.491 | 0.619 | 0.448 |

Both selected forests use balanced weights and a 0.7 cutoff. Each saved file contains the fitted forest under `model` and the threshold under `cutoff`. Use `model.predict_proba(X)[:, 1] > cutoff` with the features above. The notebook reloads each file and verifies the validation counts.

The radar model missed 13,530 of 18,605 positive pixels. With the same depth and weighting, lowering its cutoff to 0.3 found more positives but produced 292,019 false alarms. Sentinel-2 had fewer false alarms, though it still missed about half the positives. The sensors cover different events and the validation samples differ in size (42 radar tiles and 12 optical tiles), so this comparison can't isolate the effect of sensor choice.
