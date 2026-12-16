# FloodMapper — PRAVIN-952006

## Objective
Build a reproducible satellite-imagery flood detection and pixel-level segmentation pipeline for **DisasterLens / FloodMapper**, grounded in empirical exploration of the **STURM-Flood** dataset before model development.

## Dataset Exploration Summary (STURM-Flood)

### 1. Archive & Metadata Inventory
Inspected the full STURM-Flood archive structure (`48,556` files total: `48,554` GeoTIFFs + `2` metadata CSVs) and 24 representative matched image/mask GeoTIFF pairs (`12` Sentinel-1 + `12` Sentinel-2) using `rasterio`, `numpy`, `pandas`, and `matplotlib`:

| Property | Sentinel-1 (SAR) | Sentinel-2 (Optical) |
| :--- | :--- | :--- |
| **Total Matched Tile Pairs** | `21,602` (`S1` + `Floodmaps`) | `2,675` (`S2` + `Floodmaps`) |
| **Coverage** | `47` EMS events · `50` AOIs · `27` countries | `29` EMS events · `18` AOIs · `19` countries |
| **Top Countries (by tiles)** | Australia (`3,450`), Ireland (`3,028`), Iran (`2,396`), Germany (`2,280`) | Diverse global EMS flood events |
| **Tile Dimensions & Resolution** | `128 × 128` px @ `10.0 m` | `128 × 128` px @ `10.0 m` |
| **Bands** | `2` (`VV`, `VH`) | `9` (`B02, B03, B04, B05, B06, B07, B08, B11, B12`) |
| **Image / Mask Dtype** | `float32` / `uint8` | `float64` / `int32` |
| **Image / Mask Nodata** | `0.0` / `99.0` | `None` / `99.0` |
| **CRS** | `19` local UTM zones (`EPSG:326xx` / `327xx`) | `16` local UTM zones (`EPSG:326xx` / `327xx`) |
| **Median `|Sat − Floodmap|` Gap** | `59.58` hours | `26.44` hours |
| **Sampled Value Range** | `VV: [-0.140, 0.941]` · `VH: [-0.466, 0.762]` | `[-0.675, 6.195]` across 9 bands (`0` NaNs) |

### 2. Key Findings & Observations
- **8:1 Sensor Imbalance:** Sentinel-1 has ~8× more tiles than Sentinel-2 (`21,602` vs. `2,675`) due to cloud cover during flood events, making SAR the primary all-weather modeling backbone.
- **100% Spatial Alignment:** Every inspected image/mask pair (`12/12` S1 and `12/12` S2) matched exactly on shape (`128 × 128`), affine transform, and UTM CRS.
- **Pre-Normalized Inputs & Signed NDWI Proxy:** GeoTIFF band descriptions are `None`, and pixel values are already normalized (including small negative values), so preprocessing pipelines must **not** apply raw-dB `10*log10` or `/10000` reflectance scaling again. For Sentinel-2 EDA visualization, we use the bounded signed-reflectance proxy `(B03 - B08) / (|B03| + |B08| + 1e-6)` to avoid `B03 + B08 ≈ 0` blow-ups and sign flips on negative normalized values (noting that physical NDWI/MNDWI thresholding requires non-negative reflectance).
- **Dtype & Metadata Schema Drift:** Sentinel-2 images are stored as `float64` with `int32` masks (vs. S1 `float32`/`uint8`), and metadata uses `sentinel_timestamp` in S2 vs. `sentinel_date` in S1. Casting S2 to `float32` halves memory footprint cleanly.
- **Multi-Class Masks, NoData (`99`), & Class Imbalance:** Per the **STURM-Flood paper** (Notarangelo et al., *Big Earth Data*, 2025, DOI: `10.1080/20964471.2025.2458714`), mask classes map to `0` = coastline/AOI background, `1` = flooded areas, `2` = rivers/banks/streams, `3` = open water, and `99` = NoData (with rare extra EMS codes such as `5`). All calculations and visualizations explicitly exclude/mask `mask == 99` (`0` NoData pixels appeared in our 24 sampled tiles, and any `99` pixels render in neutral gray rather than clipping into valid classes). Across valid pixels, background (`Class 0`) dominates (`85.62%` in S1; `75.97%` in S2), while `Class 1` is `11.10%` / `17.56%`, `Class 2` is `2.57%` / `3.23%`, and `Class 3` is `0.00%` / `3.13%`. Explicit class remapping (`ignore_index=99`) + Dice/Focal loss will be essential.
- **Leakage-Free Splits:** Tiles share Copernicus EMS activation codes (`ems_code`) and AOIs (`aoi_code`), so train/val/test splits must group strictly by `ems_code`.

## Event-Based Dataset Splitting (Issue #3 / #83)

### 1. Splitting Strategy & Anti-Leakage Guarantees
To prevent spatial, temporal, and cross-sensor data leakage, `create_splits.py` performs deterministic (`SEED = 42`) **event-level grouping strictly by Copernicus EMS activation code (`ems_code`)**:
- **Unified Multi-Sensor Grouping:** Combines `Sentinel1_metadata.csv` (`21,602` tiles, `47` events) and `Sentinel2_metadata.csv` (`2,675` tiles, `29` events) into `24,277` total image/mask pairs across `60` unique EMS events. All `16` cross-sensor events present in both Sentinel-1 and Sentinel-2 are kept atomic inside a single split.
- **Balanced 70:15:15 Assignment:** Events are sorted descending by tile count (deterministic tie-breaking via `SEED = 42`) and assigned with a greedy capacity-targeted allocator, followed by bounded pairwise swap refinement to match the `70:15:15` tile ratio and balance S1/S2 sensor proportions without ever splitting an event.
- **Strict NoData (`99`) Exclusion:** Local GeoTIFF flood masks (`24` tiles across `19` events) are inspected with `rasterio`. Pixels equal to `99` (`NoData`) are excluded from every denominator; `flooded_pct` measures `Class 1 / valid_pixels`, while `water_pct` measures `(Class 1 + Class 2 + Class 3) / valid_pixels`.

### 2. Verified Split Summary (`splits.csv`, `24,277` rows)

| Split | Events | Total Tiles | Share | S1 Tiles | S2 Tiles | Local Masks | Flooded % (Class 1) | Water % (Classes 1–3) | NoData (`99`) % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **train** | 25 | 16,994 | 70.00% | 15,122 | 1,872 | 17 | 17.83% | 20.54% | 0.00% |
| **val** | 18 | 3,641 | 15.00% | 3,239 | 402 | 4 | 3.85% | 9.42% | 0.00% |
| **test** | 17 | 3,642 | 15.00% | 3,241 | 401 | 3 | 8.46% | 21.43% | 0.00% |
| **Total** | **60** | **24,277** | **100.00%** | **21,602** | **2,675** | **24** | — | — | — |

### 3. Automated Verification Checks
All 5 automated assertions in `create_splits.py` and `event_based_splitting.ipynb` pass:
- `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0` (zero event overlap)
- `max_splits_per_event = 1` (all `16` cross-sensor events remain atomic)
- Exact `70.00% / 15.00% / 15.00%` tile distribution across `24,277` rows with `0` missing values

## Workspace Contents
- `flood_mapping.ipynb` — Executed EDA notebook covering metadata inventory, `rasterio` GeoTIFF inspection, class imbalance plots, and Sentinel-1 / Sentinel-2 visualizations.
- `create_splits.py` — Deterministic, event-grouped `70:15:15` splitting script with anti-leakage assertions and NoData-excluded pixel statistics.
- `splits.csv` — Generated event-grouped split manifest (`24,277` rows: `sensor`, `ems_code`, `aoi_code`, `country`, `image_filename`, `mask_filename`, `split`).
- `event_based_splitting.ipynb` — Executed verification notebook with split summary tables, sensor/water distribution charts, and anti-leakage checks.
- `README.md` — Summary of dataset exploration findings and event-based splitting methodology.
