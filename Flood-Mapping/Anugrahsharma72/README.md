# FloodMapper Workspace — Anugrahsharma72

Individual contributor workspace for the **FloodMapper** module of **DisasterLens** (OpenCode — Issue #1).

## Folder Structure

```text
Flood-Mapping/Anugrahsharma72/
├── flood_mapping.ipynb
└── README.md
```

No large datasets or trained model weights are committed here.

## Dataset Source

Using the dataset listed in [Flood-Mapping/README.md](../README.md):

- **Kaggle:** [Satellite Imagery Dataset for Flood Mapping](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- **Original Source:** [Zenodo – Flood Dataset](https://zenodo.org/records/12748983)

Refer to the original source for licensing and usage details.

## Planned Approach

1. **Data Exploration:** Inspect image bands, resolutions, class balance (flood vs. non-flood), and missing/noisy pixels.
2. **Preprocessing:** Align masks with imagery, normalize/scale channels, handle nodata values, and split data without leakage across tiles/events.
3. **Baseline Models:** Start with classical ML baselines (**Random Forest**, **SVM**) on pixel/spectral features before moving to deep learning (**U-Net** segmentation).
4. **Evaluation:** Track metrics suited for imbalanced flood masks — **IoU (Jaccard)**, **Dice / F1 score**, **Precision**, and **Recall**.
5. **Visualization:** Plot input imagery, ground-truth masks, and predicted flood maps side by side to inspect false positives and missed water regions.
