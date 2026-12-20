# FloodMapper — STURM-Flood Dataset Exploration (`parvarh26`)

## Contributor
- **Name:** Parv Arhatia
- **GitHub:** `@parvarh26`
- **College:** Chandigarh University (B.Tech CSE, 2nd Year)

## Dataset Acquisition & Structure
Explored the **STURM-Flood** dataset ([Zenodo Record 12748983](https://zenodo.org/records/12748983)) locally without committing large dataset files to Git:
- `Sentinel1/`: `21,602` dual-band `S1/` GeoTIFF patches + `21,602` `Floodmaps/` ground-truth masks + `Sentinel1_metadata.csv`
- `Sentinel2/`: `2,675` 9-band `S2/` GeoTIFF patches + `2,675` `Floodmaps/` ground-truth masks + `Sentinel2_metadata.csv`

## Metadata & Rasterio Findings
1. **Event & Geographic Coverage:**
   - **Sentinel-1 (`21,602` patches):** Spans `47` Copernicus EMS events across `27` countries (`Riverine flood`: `15,487`, `Flash flood`: `5,709`, `Coastal flood`: `349`, `Ice jam flood`: `57`), led by Australia (`3,450`), Ireland (`3,028`), and Iran (`2,396`).
   - **Sentinel-2 (`2,675` patches):** Spans `29` EMS events across `19` countries (`Flash flood`: `1,697`, `Riverine flood`: `807`, `Coastal flood`: `171`), led by Togo (`623`), Mexico (`461`), and Spain (`397`).
2. **Imagery Specifications (6 GeoTIFF Pairs Inspected with `rasterio`):**
   - **Sentinel-1 (`S1`):** `(2, 128, 128)` `float32`, `nodata=0.0`, UTM projections (`EPSG:32631`, `32632`); after explicitly excluding `0.0` NoData values and `NaN`, observed valid values span from `-0.1452` to `1.0671`.
   - **Sentinel-2 (`S2`):** `(9, 128, 128)` `float64`, UTM projections (`EPSG:32630`, `32635`), observed `nodata` values of either `None` (`EMSR279`, `EMSR292`) or `nan` (`EMSR326`), valid values from `-0.7198` to `4.5258`.
3. **Mask Characteristics & Modeling Implications:**
   - Masks are `128x128` arrays stored as `uint8` (S1) or `int32` (S2) with `nodata=99.0`.
   - Valid semantic class counts exclude NoData (`99` / `msk.nodata`), which is tracked separately (`0` NoData pixels in the 6 inspected tiles); observed valid classes extend beyond binary `{0, 1}` (`{0, 1, 2, 5}` — `EMSR260` has `{0: 12631, 2: 3656, 5: 97}`, `EMSR279` has `{0: 13675, 1: 912, 2: 1797}`, and `EMSR261` has `{0: 16165, 1: 219}`).
   - Explicit NoData filtering (`0.0` for S1, `NaN` for S2, `99` for masks), label remapping, and imbalance-aware segmentation losses (e.g., Dice + Focal loss) are essential in subsequent modeling tasks.

## Notebook Visualizations
See [`flood_mapping.ipynb`](flood_mapping.ipynb) for executable code and embedded outputs covering country/event distributions, `rasterio` metadata audit tables, Sentinel-1 dual-band VV/VH + mask plots, and Sentinel-2 band composite + mask visualizations.


---

## Issue #83 — Event-Based Cross-Modal Dataset Splitting (`70:15:15`)

- **Deliverables:**
  - [`event_splitting.ipynb`](./event_splitting.ipynb): Reproducible (`RANDOM_SEED = 42`) end-to-end event-based splitting workflow, leakage proofs, and visual diagnostics.
  - [`splits.csv`](./splits.csv): Full manifest covering all **24,277** STURM-Flood patches (`21,602` Sentinel-1 + `2,675` Sentinel-2) with `sensor`, `tile_id`, `ems_code`, `aoi_code`, `event_type`, `country`, `split`, `valid_pixels`, `water_pixels`, `nodata_pixels`, and `water_pct`.
- **Cross-Modal Leakage Prevention:** Across `60` unique EMS flood events, `16` events (and `898` identical tile filenames) span both Sentinel-1 and Sentinel-2. Grouping strictly on `ems_code` keeps every event's S1 and S2 imagery and masks locked into a single split (`train∩val = 0`, `train∩test = 0`, `val∩test = 0`; `898/898` co-registered pairs matched).
- **Exact Pixel Scan & NoData (`99`) Exclusion:** All `397,754,368` pixels across the `24,277` ground-truth `Floodmaps/*.tif` masks were scanned directly, filtering `msk == 99` and `msk.nodata` before computing official binary water coverage (`val > 0`, matching `STURM-WEO/STURM-Flood` `utils/utility.py`). All released `Floodmaps/` TIFFs contain `0` pixels equal to `99` (GeoTIFF `nodata` tag `99.0`), with `29.09%` global water coverage (`20.98%` class `1` alone).

### Summary Table

| Split | Events | Cross-Modal Events | Total Images | Total Share | S1 Images | S2 Images | Water % (excl. `99`) | S1 Water % | S2 Water % | NoData (`99`) Px |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 34 | 7 | 16,991 | 69.99% | 15,114 (69.97%) | 1,877 (70.17%) | 29.06% | 28.83% | 30.95% | 0 |
| `val` | 13 | 3 | 3,645 | 15.01% | 3,246 (15.03%) | 399 (14.92%) | 29.05% | 30.18% | 19.89% | 0 |
| `test` | 13 | 6 | 3,641 | 15.00% | 3,242 (15.01%) | 399 (14.92%) | 29.25% | 30.47% | 19.40% | 0 |
| **Total** | **60** | **16** | **24,277** | **100.00%** | **21,602** | **2,675** | **29.09%** | **29.28%** | **27.58%** | **0** |

---

## Issue #98 - Random Forest Baseline (Sentinel-1 & Sentinel-2)

- **Deliverables:**
  - [`random_forest_baseline.ipynb`](./random_forest_baseline.ipynb): Executed end-to-end training, validation tuning, feature importance, confusion matrices, and qualitative prediction maps (`RANDOM_SEED = 42`).
  - [`models/rf_sentinel1.joblib`](./models/rf_sentinel1.joblib) (`0.67 MB`) & [`models/rf_sentinel2.joblib`](./models/rf_sentinel2.joblib) (`0.47 MB`): Best tuned Random Forest bundles (model + feature names + hyperparameters + validation metrics).
  - [`rf_tuning_results.csv`](./rf_tuning_results.csv) & [`rf_validation_comparison.csv`](./rf_validation_comparison.csv): Full 6-config validation sweep per sensor and side-by-side comparison.

### Sampling Strategy & Features
- **Event Isolation (`splits.csv`):** Strictly trains on `train` events and evaluates/tunes on `val` events (`test` split untouched).
  - **Sentinel-1:** `116` train tiles across `29` events (`69,600` sampled pixels, `46.24%` water) and `36` val tiles across `9` events (`90,000` sampled pixels, `14.41%` water). Features (`5`): `VV`, `VH`, `VV_minus_VH`, `VH_over_VV`, `SAR_mag`.
  - **Sentinel-2:** `36` train tiles across `12` events (`21,600` sampled pixels, `47.31%` water) and `21` val tiles across `7` events (`52,500` sampled pixels, `35.08%` water). Features (`12`): `B2-B8, B11, B12`, `NDWI`, `MNDWI`, `NDVI`.
- **Train vs Val Sampling:** Training uses class-stratified capped sampling (`<= 600` valid pixels/tile, up to `300` water + `300` non-water) so each tile contributes at most `600` balanced pixels without letting large tiles dominate (capping is per tile rather than per event). Validation uses uniform random sampling (`<= 2,500` valid pixels/tile) to preserve each unseen event's natural flood ratio. All NoData pixels (`99`, S1 `0.0`, S2 `NaN`) are filtered before feature computation.

### Validation Results & Key Observations

| Sensor | Best Params (`n_est / depth / min_leaf / cw`) | Val Accuracy | Val Precision | Val Recall | Val F1 | Val IoU | Val ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sentinel-1 (SAR)** | `60 / 8 / 10 / None` | 0.8952 | 0.6053 | 0.7838 | **0.6831** | **0.5187** | **0.9034** |
| **Sentinel-2 (Optical)** | `60 / 8 / 10 / None` | 0.7669 | 0.8233 | 0.4272 | 0.5625 | 0.3913 | 0.8558 |

1. **Regularization beats depth under event-based splits:** Across both sensors, shallower regularized trees (`max_depth=8, min_samples_leaf=10`) outperformed deeper configs (`max_depth=12` or `16`), which overfit training-event backscatter/reflectance distributions and dropped on unseen validation events.
2. **Stratified train sampling vs `class_weight="balanced"`:** Because stratified per-tile train sampling already provides ~46-47% water pixels, adding `class_weight="balanced"` pushes recall slightly higher (`0.8136` on S1) at the cost of precision (`0.5351`), lowering overall F1.
3. **SAR vs Optical trade-off:** Sentinel-1 achieved stronger F1 (`0.6831` vs `0.5625`) and ROC-AUC (`0.9034` vs `0.8558`) with high flood recall (`0.7838`), helped by cloud-independent SAR signals and broader event coverage (`29` train events). Sentinel-2 achieved higher precision (`0.8233`) when clear optical water indices (`NDWI`/`MNDWI`) matched, but lower recall (`0.4272`) across unseen cloud/turbidity conditions.
