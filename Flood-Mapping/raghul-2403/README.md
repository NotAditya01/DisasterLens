# FloodMapper workspace · raghul-2403

This workspace starts with an inventory of the imagery and labels on disk. Run `floodmapper_setup.ipynb` from this folder and set `FLOOD_DATA_DIR` to the extracted dataset directory before starting the Jupyter kernel. The notebook uses only the Python standard library and does not download data.

## Dataset

- [Satellite Imagery Dataset for Flood Mapping on Kaggle](https://www.kaggle.com/datasets/cosmicvoyager06/satellite-imagery-dataset-for-flood-mapping)
- [Original Zenodo record](https://zenodo.org/records/12748983)

See the original record for licensing and usage conditions. Keep imagery and generated artifacts outside Git.

## Experiment plan

1. Inspect the directory layout and verify that image tiles match their flood masks for each sensor.
2. Split by flood event before sampling pixels. Keep validation and test events separate from training.
3. Train separate Sentinel-1 and Sentinel-2 baselines and compare flood-class precision, recall, and intersection over union on validation events. Reserve the test events for final evaluation.
