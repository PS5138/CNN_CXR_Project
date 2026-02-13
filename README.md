# Chest X-Ray Multi-Label Classification with a Custom CNN

A deep learning project for multi-label classification of chest X-ray images into 15 pathological conditions using PyTorch. Built as part of the MSc in Health Data Analytics and Machine Learning at Imperial College London.

## Overview

This project classifies frontal-view chest X-rays from the [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) dataset into 15 diagnostic categories:

> Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, Emphysema, Fibrosis, Hernia, Infiltration, Mass, No Finding, Nodule, Pleural Thickening, Pneumonia, Pneumothorax

Each image can have **multiple labels** (e.g. a single X-ray showing both Atelectasis and Effusion), making this a multi-label classification problem.

## Dataset

- **Source:** NIH ChestX-ray14 — 112,120 frontal-view chest X-rays from 30,805 unique patients
- **Split:** 70% train (78,484) / 15% validation (16,818) / 15% test (16,818)
- **Challenge:** Severe class imbalance — "No Finding" has 60,361 samples while "Hernia" has just 227

The dataset is not included in this repository due to its size (~84 GB).

## Approach

### 1. Transfer Learning Baseline (ResNet18)

Started with a pretrained ResNet18 (ImageNet weights) as a baseline:
- Tried both **frozen backbone** (only training the final FC layer) and **full fine-tuning**
- Both approaches plateaued quickly — most learning happened in the first epoch
- Rare classes were barely detected

This motivated building a custom architecture with more control over the design choices.

### 2. Custom CNN (Final Model)

Designed a 6-block CNN from scratch, arriving at the final architecture through ~20 iterative experiments:

**Architecture:**
- 6 convolutional blocks (1 &rarr; 32 &rarr; 64 &rarr; 128 &rarr; 256 &rarr; 256 &rarr; 512 channels)
- Each block: Conv2d (3x3) &rarr; BatchNorm &rarr; LeakyReLU
- MaxPool after blocks 1, 3, and 5
- Classifier: AdaptiveAvgPool &rarr; FC(512) &rarr; FC(256) &rarr; FC(15) with BatchNorm, LeakyReLU, and Dropout(0.2)
- Kaiming Normal weight initialisation

**Training configuration:**
- **Loss:** BCEWithLogitsLoss with capped class weights (neg/pos ratio, capped at 20.0)
- **Optimiser:** Adam (lr=5e-4)
- **Scheduler:** ReduceLROnPlateau (monitoring macro F1, factor=0.5, patience=3)
- **Augmentation:** Random affine (5-degree rotation, slight translation), horizontal flip, colour jitter
- **Input:** Greyscale, resized to 224x224, normalised using training set statistics
- **Epochs:** 35

### Key Experiments & Findings

| Change | Effect |
|--------|--------|
| Dropout 0.5 &rarr; 0.2 | First meaningful AUROC improvement |
| Learning rate 1e-4 &rarr; 5e-4 | AUROC jumped from 0.65 to 0.69 |
| AvgPool instead of MaxPool | Worsened performance |
| log(pos_weights) in loss | Specificity shot to 98% but sensitivity crashed to 4% |
| Focal Loss | Did not outperform weighted BCE |
| sqrt(pos_weights) | Slightly better balance but still poor sensitivity |
| Raw weights capped at 20 + BCE | Best balance — sensitivity rose to 38% with 75% specificity |
| LR scheduler | Enabled continued learning in later epochs |

## Results

Evaluated on the held-out test set using per-class optimal thresholds (Youden's J statistic):

| Metric | Score |
|--------|-------|
| Macro AUROC | **0.81** |
| Macro AUPR | 0.26 |
| Macro Accuracy | 0.75 |
| Macro Recall (Sensitivity) | 0.74 |
| Macro Specificity | 0.75 |
| Macro F1 | 0.24 |

**Per-class AUROC highlights:**
- Emphysema: 0.91
- Cardiomegaly: 0.90
- Edema: 0.89
- Pneumothorax: 0.87
- Infiltration: 0.70 (lowest)

## Project Structure

```
├── README.md
├── Scripts/
│   ├── toy_dataset.ipynb           # Main notebook — full pipeline & experiments
│   ├── creating_merged_dataset.py  # Merges image paths with CSV labels into a pickle file
│   └── labels_pp.py               # Exploratory script for label analysis
└── Data/                           # Not included (NIH ChestX-ray14, ~84 GB)
```

## How to Reproduce

1. Download the [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) dataset
2. Place the extracted images and `Data_Entry_2017_v2020.csv` into `Data/Extracted_Data/`
3. Run `Scripts/creating_merged_dataset.py` to generate the merged dataset pickle
4. Run through `Scripts/toy_dataset.ipynb`

## Requirements

- Python 3.10+
- PyTorch
- torchvision
- scikit-learn
- pandas
- numpy
- matplotlib
- Pillow
