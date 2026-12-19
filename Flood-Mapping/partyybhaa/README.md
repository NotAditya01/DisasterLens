\# Random Forest Baseline for Flood Mapping



\## Contributor



GitHub: partyybhaa



\## Objective



\[Explain why you trained separate models for Sentinel-1 and Sentinel-2.]



\## Dataset



\- Dataset: STURM-Flood

\- Source: https://zenodo.org/records/12748983

\- Total tiles: 24,277

\- Sentinel-1 tiles: 21,602

\- Sentinel-2 tiles: 2,675



\## Event-Based Splitting



Split source: Flood-Mapping/PRAVIN-952006/splits.csv



Credit: PRAVIN-952006



| Sensor | Training | Validation | Testing |

|---|---:|---:|---:|

| Sentinel-1 | 15122 | 3239 | 3241 |

| Sentinel-2 | 1872 | 402 | 401 |



Overlapping flood events: 0



\## Pixel Sampling



\- Random seed: 42

\- Maximum training tiles per sensor: 600

\- Maximum validation tiles per sensor: 200

\- Training pixels per tile: 128

\- Validation pixels per tile: 256

\- Flood class: 1

\- Non-flood classes: 0, 2, 3, 4, 5

\- Invalid pixels excluded



\[Explain why sampling pixels and separating flood events are useful.]



\## Model Configuration



\- Algorithm: Random Forest Classifier

\- Number of trees: 60

\- Minimum samples per leaf: 5

\- Maximum depths evaluated: 12 and 20

\- Class weights evaluated: None and balanced

\- Model selection metric: Validation F1 score



Best configuration for both sensors:

\- Maximum depth: 12

\- Class weight: None



\## Validation Results



| Metric | Sentinel-1 | Sentinel-2 |

|---|---:|---:|

| Accuracy | 0.8731 | 0.9291 |

| Precision | 0.2963 | 0.4984 |

| Recall | 0.5905 | 0.4382 |

| F1 Score | 0.3946 | 0.4664 |

| IoU | 0.2458 | 0.3041 |

| Average Precision | 0.2264 | 0.4009 |



\## Observations



\[Compare the precision, recall and F1 scores of the two models.]



\## Limitations



\[Explain why accuracy alone can be misleading and why

these validation results should not be treated as final

test-set performance.]



\## Reproduction



Environment: Kaggle Notebook

Scikit-learn version: 1.6.1



1\. Attach the STURM-Flood dataset.

2\. Attach the credited splits.csv file.

3\. Open and execute random\_forest\_baseline.ipynb.

4\. Review the validation results and saved models.



The held-out test split was not used for training

or hyperparameter selection.



\## Saved Files



\- random\_forest\_baseline.ipynb

\- Sentinel1\_random\_forest.joblib

\- Sentinel2\_random\_forest.joblib

\- validation\_results.csv



Both saved models were successfully reloaded and

their validation F1 scores reproduced.




