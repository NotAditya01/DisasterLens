
# FloodMapper – Individual Contributor Workspace

## About
This workspace is created as part of the DisasterLens FloodMapper project.

## Objective
To explore satellite imagery and develop machine learning-based approaches for detecting and mapping flooded regions.

## Planned Approach
1. Understand the FloodMapper project and its objectives.
2. Explore and understand the satellite imagery dataset.
3. Perform exploratory data analysis (EDA).
4. Study preprocessing techniques for satellite images.
5. Explore suitable machine learning and deep learning approaches.
6. Evaluate and visualize the results.

## Dataset Source
STURM-Flood dataset: https://zenodo.org/records/12748983
## Tools and Technologies
- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Deep Learning frameworks (as required)

## Current Status
Initial workspace setup.

## Issue #3: Event-Based Dataset Splitting

### Objective
Prepare the STURM-Flood dataset for model development by splitting it into train, validation and test sets at the **flood-event level**, so that no event appears in more than one split. Tiles from the same flood are near-copies of each other (same place, same time, same conditions). A tile-level split would put near-duplicates of test images into training and inflate test scores. This is called data leakage.

No dataset files or satellite images are included in this repository. Only `splits.csv`, the notebook and this README are.

### Dataset summary
- 24,277 images in total: 21,602 Sentinel-1 and 2,675 Sentinel-2 tiles.
- Each image has a mask with the same filename in the matching `Floodmaps` folder.
- **60 flood events** (identified by the `EMSR…` code in the filename): 16 have both Sentinel-1 and Sentinel-2 tiles, 31 have Sentinel-1 only, and 13 have Sentinel-2 only.
- Mask values are 0 (not water), 1–5 (water classes) and 99 (NoData).

### Methodology

1. **Extract event IDs.** The event ID is the `EMSR…` code at the start of each filename (for example, `EMSR470` from `EMSR470_AOI01_38_10_2_1.tif`). This gives 60 events, matching the number in the dataset description.

2. **Keep images and masks together.** A mask shares its image's filename, so every image and mask follows its event. Because the split is made on a single table of events covering both sensors, Sentinel-1 and Sentinel-2 tiles of the same event always land in the same split.

3. **Handle NoData.** The mask value 99 marks NoData and is excluded from all water calculations:

   `water % = pixels of classes 1–5 ÷ valid pixels × 100`, where `valid pixels = all pixels − NoData pixels`.

   No NoData pixels were found in this dataset (0 in every split), and no unexpected mask values were found (anything other than 0–5 and 99).

4. **Split the events.** Events are very uneven in size (the largest, EMSR429, holds 9.8% of all images; many hold fewer than 100 tiles). A plain random split of events cannot hit 70/15/15, so:
   - Events are placed **largest first**.
   - Each event goes, by seeded random choice, to a split with probability proportional to how far that split is below its target share (70% train, 15% val, 15% test).
   - This is repeated for 1,000 seeds (0–999).

5. **Select the seed.** Each candidate split is scored on three gaps per split, in percentage points:
   - total image share versus its target,
   - Sentinel-2 image share versus its target (Sentinel-2 has only 2,675 tiles, so it needs its own term), and
   - water % versus the dataset-wide water %.

   The seed with the lowest total score was used: **seed 830, score 12.52**. The seed was chosen only from these properties of the data, never from model performance, so the test set remains an unbiased check.

6. **Save and verify.** The final assignment is written to `splits.csv`, then checked for event overlap and reproducibility (see Verification).

### Results

**Split summary (both sensors)**

| Split | Images | Events | Image share (%) | Water (%) | NoData pixels |
|---|---|---|---|---|---|
| train | 16,980 | 40 | 69.94 | 28.86 | 0 |
| val | 3,642 | 5 | 15.00 | 29.88 | 0 |
| test | 3,655 | 15 | 15.06 | 29.36 | 0 |

**Split summary per sensor**

| Split | Sensor | Images | Events | Share within sensor (%) | Water (%) |
|---|---|---|---|---|---|
| train | S1 | 15,143 | 33 | 70.10 | 28.60 |
| train | S2 | 1,837 | 19 | 68.67 | 31.04 |
| val | S1 | 3,354 | 3 | 15.53 | 32.06 |
| val | S2 | 288 | 2 | 10.77 | 4.55 |
| test | S1 | 3,105 | 11 | 14.37 | 29.58 |
| test | S2 | 550 | 8 | 20.56 | 28.10 |

**Validation events**

| Event | S1 tiles | S2 tiles | Total |
|---|---|---|---|
| EMSR352 | 1,951 | 0 | 1,951 |
| EMSR275 | 920 | 0 | 920 |
| EMSR637 | 483 | 0 | 483 |
| EMSR326 | 0 | 238 | 238 |
| EMSR492 | 0 | 50 | 50 |

**Class shares per split (% of valid pixels; 0 = not water, 1–5 = water classes)**

| Split | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| train | 71.14 | 18.87 | 2.58 | 2.41 | 0.17 | 4.83 |
| val | 70.12 | 27.87 | 1.02 | 0.02 | 0.22 | 0.75 |
| test | 70.64 | 23.93 | 2.38 | 0.59 | 0.40 | 2.05 |

The chart of tiles per event, coloured by split, is in the notebook (Step 10).

### Verification

- **Event-overlap check: passed.** train–val, train–test and val–test share **0** events. Every event and every image has exactly one split, and no image is left unassigned.
- **Reproducibility.** The selection uses fixed seeds, so the same code always gives the same assignment. `splits.csv` has 24,277 rows and md5 `51f339a7223da11b323d296169e7f5db`, which stayed identical after restarting the session and rerunning the whole notebook.

### Deliverables

| File | Description |
|---|---|
| `splits.csv` | One row per image: `image_id`, `sensor`, `event_id`, `split`. Masks share their image's filename. |
| `event_splitting.ipynb` | Full code, outputs, summary tables, overlap check and observations. |
| `README.md` | This document. |

### How to reproduce
1. Download STURM-Flood (link in the Flood-Mapping README) and extract it so that the `Sentinel1` and `Sentinel2` folders sit under one `Dataset` folder.
2. Set `ROOT` in `event_splitting.ipynb` to that folder and run all cells in order. The seed search is fixed (seeds 0–999), so the result is `splits.csv` with the md5 above.

### Observations

- **The overall balance is very close to the target.** Image shares are 69.94 / 15.00 / 15.06 against 70 / 15 / 15, and water % is 28.86 / 29.88 / 29.36, within about 1 percentage point across splits. NoData does not occur, so water percentages are unaffected by it.
- **Sentinel-1 is well balanced, but Sentinel-2 is not.** Sentinel-1 shares are 70.10 / 15.53 / 14.37. Sentinel-2 shares are 68.67 / 10.77 / 20.56, because Sentinel-2 has only 2,675 tiles across 29 events, so the large events cannot be divided evenly. The Sentinel-2 share gaps (1.33 + 4.23 + 5.56 = 11.12) make up about 11 of the 12.52 score points, so the imbalance is almost entirely there.
- **The Sentinel-2 validation subset is unrepresentative.** It holds only 288 tiles from 2 events (EMSR326 and EMSR492), with 4.55% water against 28–31% in every other subset. Sentinel-2 validation scores would therefore say little about flooded scenes.
- **No validation event has both sensors.** The three Sentinel-1 validation events and the two Sentinel-2 validation events are different events, so paired Sentinel-1 + Sentinel-2 models cannot be validated on the same scenes. The split rule (an event stays in one split) was kept, and this is a consequence of it.
- **One event dominates validation.** EMSR352 contributes 1,951 of the 3,642 validation images (about 54%). Validation results will depend heavily on that one flood. The test set has 15 events and is more diverse.
- **Event sizes are heavily skewed.** The chart shows a few events with 1,000–2,400 tiles and a long tail of events with under 100 tiles. The three largest events (EMSR429, EMSR342, EMSR352) hold 9.8%, 8.6% and 8.0% of all images.
- **Class distributions differ between splits.** Class 1 dominates the water pixels everywhere (18.87% in train, 27.87% in val, 23.93% in test). Classes 3 and 5 are almost absent in validation (0.02% and 0.75%) but common in training (2.41% and 4.83%). Class 4 is rare in every split (below 0.5%). Per-class validation metrics for classes 3–5 would be unreliable, and class imbalance means plain accuracy would be misleading, since about 71% of pixels are not water.

### Limitations

- With only 60 events of very different sizes, an exact 70/15/15 split on every measure is impossible. The score balances image share, Sentinel-2 share and water %, but not class shares or per-sensor water %. Adding those would be a natural improvement.
- Events from the same region or season can still resemble each other across splits, since the split only guarantees that no single event is shared.
- Splitting by event means validation and test depend on which few large events they get. A different seed would give a different, equally valid split.