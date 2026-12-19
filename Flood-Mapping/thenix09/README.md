# Flood Mapping

## Objective

To identify and map flood-affected areas using satellite imagery and machine learning.

## Proposed Approach

* Collect satellite images of flood-affected regions.
* Preprocess the images and prepare the dataset.
* Train a U-Net segmentation model to identify flooded areas.
* Evaluate the model using IoU and Dice Score.
* Visualize the predicted flood regions.

## Dataset Source

I plan to use the STURM-Flood dataset specified by the DisasterLens project, which uses Sentinel-1 and Sentinel-2 satellite imagery for flood mapping.

Project reference: https://github.com/opencodeiiita/DisasterLens

## Tools and Technologies

* Python
* Jupyter Notebook
* NumPy
* Matplotlib
* PyTorch

## Contributor

GitHub: thenix09



\## Dataset Exploration



\### Dataset: STURM-Flood



The dataset was downloaded locally and explored using Python and Jupyter Notebook. Representative images were accessed directly from the ZIP archive to avoid unnecessary extraction.



\### Dataset Statistics



| Category | Count |

|---|---:|

| Sentinel-1 images | 21,602 |

| Sentinel-2 images | 2,675 |

| Sentinel-1 flood masks | 21,602 |

| Sentinel-2 flood masks | 2,675 |

| Total matched pairs | 24,277 |

| Total TIFF files | 48,554 |



\### Image Properties



\- Sample image dimensions: 128 × 128 pixels.

\- Sentinel-1: 2 bands, float32.

\- Sentinel-2: 9 bands, float64.

\- Both sample flood masks contain a single band.

\- Mask NoData value: 99.



\### Key Findings



\- Satellite images and their corresponding masks were matched using filenames.

\- Different satellite bands show different levels of contrast.

\- The selected Sentinel-1 mask contains classes 0, 2 and 5.

\- The selected Sentinel-2 mask contains classes 0, 1 and 2.

\- Class 0 occupies 77.09% and 83.47% of the respective sample masks, showing class imbalance in these samples.



\### Libraries Used



\- NumPy

\- Rasterio

\- Matplotlib

\- Zipfile

\- Pathlib



\### How to Run



1\. Download the STURM-Flood dataset from the link provided in the main Flood-Mapping README.

2\. Place archive.zip on your Desktop or update zip\_path in the notebook.

3\. Open flood\_mapping.ipynb in Jupyter Notebook.

4\. Run all cells.



\### Conclusion



The dataset structure, image properties, pixel values and flood masks were explored successfully. Satellite bands and corresponding masks were visualized to understand the data before model development.



No model training was performed, and the dataset is not included in the repository.



\## Random Forest Baseline



\### Objective



Train and compare separate Random Forest classifiers for flood detection using Sentinel-1 and Sentinel-2 satellite imagery.



\### Dataset Splitting



The event-based splits from `PRAVIN-952006/splits.csv` were reused. Event overlap and image-mask paths were independently verified before training.

The test split was not used for training or hyperparameter tuning.



\### Sampling Strategy



Random seed: 42

Training tiles: 1,000 per sensor

Validation tiles: 300 per sensor

Maximum sampled pixels per tile: 200

Sentinel-1 features: 2 bands

Sentinel-2 features: 9 bands

Class 1 was treated as flooded.

Classes 0, 2 and 3 were treated as non-flooded.

Other mask classes, including reservoirs, lakes and NoData, were excluded.

Non-finite feature values were removed.



| Sensor | Training pixels | Validation pixels |

|---|---:|---:|

| Sentinel-1 | 199326 | 58428 |

| Sentinel-2 | 200000 | 59400 |



\### Model Training



Three Random Forest configurations were evaluated for each sensor using different numbers of trees and maximum depths.

Balanced class weights were used to address class imbalance. The minimum samples per leaf was set to 5. The best models were selected using validation F1 score.



| Sensor | Trees | Maximum depth |

|---|---:|---:|

| Sentinel-1 | 50 | 10 |

| Sentinel-2 | 100 | 20 |



\### Validation Results



| Metric | Sentinel-1 | Sentinel-2 |

|---|---:|---:|

| Accuracy | 0.8450 | 0.9178 |

| Precision | 0.3555 | 0.5170 |

| Recall | 0.8229 | 0.5546 |

| F1 Score | 0.4965 | 0.5351 |

| IoU | 0.3302 | 0.3653 |



\### Observations



Sentinel-2 achieved a higher F1 score and IoU on its sampled validation set. Sentinel-1 achieved higher recall but generated more false positives.

Increasing model complexity reduced Sentinel-1 validation performance, while Sentinel-2 showed a small improvement.

The validation sets contained fewer flooded pixels than the training sets. Therefore, accuracy alone was not sufficient for model selection.

The results are based on sampled pixels from separate sensor validation sets and do not establish performance on unseen test events.



\### Saved Models



`models/sentinel1\_rf.joblib`

`models/sentinel2\_rf.joblib`

Both models were reloaded and their predictions were verified against the original trained models.



\### Reproduction



1.Download the STURM-Flood dataset.

2.Place `archive.zip` on the Desktop or update the dataset path.

3.Install NumPy, Pandas, Rasterio, Matplotlib, Scikit-learn and Joblib.

4.Open `random\_forest\_baseline.ipynb`.

5.Run all cells in order.



\### References

Dataset: https://zenodo.org/records/12748983

Research paper: https://doi.org/10.1080/20964471.2025.2458714

Event-based splits: `Flood-Mapping/PRAVIN-952006/splits.csv`



