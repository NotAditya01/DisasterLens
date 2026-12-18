# FloodMapper - mansisaoji

## Dataset
STURM-Flood: https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping

## Planned approach
1. Explore dataset ; Sentinel-1/2 images and masks
2. Split by flood event to avoid leakage in order to prepare the Flood dataset for model development
3. Training model
4. Model Evaluation 


## Issue #3: Event-Based Dataset Splitting

### Methodology

STURM-Flood dataset has 24,277 paired satellite image and mask tiles across 60 unique flood events (21,602 Sentinel-1 tiles from 47 events and 2,675 Sentinel-2 tiles from 29 events). First, I verified the folder structure and metadata CSVs, confirmed that all image and mask files were present with zero missing files, and checked the mask pixel values across the entire dataset using rasterio. All mask values fell in the range 0 to 5, with zero pixels equal to 99 (NoData).

To prevent data leakage between training and evaluation, I extracted flood event IDs from the ems_code column and grouped the dataset at the event level instead of randomly shuffling individual tiles to ensure there would be no overlapping and data leakage. Each tile remained paired with its matching mask, and all Sentinel-1 and Sentinel-2 tiles belonging to the same flood event were assigned to the exact same split. Using a fixed random seed of 42 and a size-aware greedy assignment targeting a 70:15:15 tile ratio, I saved the final assignments to splits.csv and verified that there are zero overlapping events between train, validation, and test.

In the final split, train has 26 events and 16,990 tiles (69.98% of the dataset), including 14,935 Sentinel-1 tiles and 2,055 Sentinel-2 tiles. Validation has 17 events and 3,643 tiles (15.01%), including 3,457 Sentinel-1 tiles and 186 Sentinel-2 tiles. Test has 17 events and 3,644 tiles (15.01%), including 3,210 Sentinel-1 tiles and 434 Sentinel-2 tiles. Across all three splits, there were 0 NoData (99) pixels. Excluding 99 from the valid pixel denominator, the water percentage for pixels equal to 1 was 27.47% in train, 2.92% in validation, and 8.78% in test. Counting all non-zero pixels (greater than 0), the water percentage was 32.64% in train, 13.83% in validation, and 27.79% in test.

### Split Summary Table

| Split | Events | Tiles | Tile % | Sentinel-1 Tiles | Sentinel-2 Tiles | NoData (`99`) px | Water % (`== 1`, excl. `99`) | Water % (`> 0`, excl. `99`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 26 | 16,990 | 69.98% | 14,935 | 2,055 | 0 | 27.47% | 32.64% |
| `val` | 17 | 3,643 | 15.01% | 3,457 | 186 | 0 | 2.92% | 13.83% |
| `test` | 17 | 3,644 | 15.01% | 3,210 | 434 | 0 | 8.78% | 27.79% |


### Overlap Verification
- **Zero event overlap:** `0` overlapping `event_id`s across `train` (`26`), `val` (`17`), and `test` (`17`) (`60` unique events total).
