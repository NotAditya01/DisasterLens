# FloodMapper – Individual Contribution

## 1. Project Overview

FloodMapper is a satellite-image-based flood detection and segmentation project under DisasterLens.

The goal is to identify flood-affected regions from Sentinel satellite imagery using machine learning and deep learning techniques.

## 2. Dataset

**Dataset:** STURM-Flood

**Source:** https://zenodo.org/records/12748983

The dataset contains satellite imagery and corresponding flood information for flood mapping research.

## 3. Proposed Approach

1. Explore the dataset using Exploratory Data Analysis (EDA).
2. Inspect image dimensions, bands, labels, and missing values.
3. Perform image preprocessing and cleaning.
4. Create leakage-free training, validation, and testing splits.
5. Train and compare Random Forest and SVM models.
6. Develop a U-Net model for pixel-level flood segmentation.
7. Evaluate models using IoU, Dice, Precision, Recall, and F1-score.
8. Visualize predicted flood masks.

## 4. Technologies

- Python
- Google Colab
- NumPy and Pandas
- Rasterio
- Matplotlib
- Scikit-learn
- PyTorch

## 5. Expected Output

The project aims to identify flood-affected pixels and generate visual flood segmentation maps from satellite imagery.

## 6. Contributor

GitHub: lakshanadevi70