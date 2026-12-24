# FloodMapper — Contributor Workspace

This workspace is for exploring satellite imagery and developing flood-water segmentation baselines.

## Dataset

The FloodMapper project lists these dataset sources:

- [Satellite Imagery Dataset for Flood Mapping (Kaggle)](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- [Original dataset record (Zenodo)](https://zenodo.org/records/12748983)

The dataset is not included in this repository.

## Planned approach

1. Inspect the satellite imagery, flood masks, metadata, and relevant dataset documentation.
2. Check image dimensions, missing or invalid values, and the alignment of images and masks.
3. Prepare consistent preprocessing for Sentinel-1 and Sentinel-2 imagery, and separate training, validation, and test data while keeping related scenes together to reduce leakage.
4. Experiment with a simple Random Forest baseline, then compare it with an SVM and a U-Net when the data and resources permit.
5. Evaluate flood predictions using Intersection over Union (IoU) and F1 score, with qualitative inspection of predicted flood masks.

## Workspace

- `flood_mapping.ipynb`: starter notebook with the experiment plan and a lightweight local dataset-directory check.
- `README.md`: dataset references and planned methodology.

This submission establishes the workspace only. No data analysis, model training, or evaluation results are claimed yet.
