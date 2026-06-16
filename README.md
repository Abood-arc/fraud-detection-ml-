# Credit Card Fraud Detection

A machine learning project for detecting fraudulent credit card transactions using classic classifiers (KNN, Linear SVM, Random Forest, MLP) on a highly imbalanced dataset, with class-imbalance handling via ADASYN oversampling and class weighting.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Models Implemented](#models-implemented)
- [Evaluation](#evaluation)
- [How to Use](#how-to-use)

## Overview

This project explores credit card fraud detection as a binary classification problem on a strongly imbalanced dataset (fraud is ~0.17% of all transactions). It covers:

- Exploratory data analysis of transaction features, time, and amount distributions.
- Handling class imbalance with **ADASYN** oversampling and with **class-weighted** loss functions.
- Feature scaling (standardization) and basic feature pruning.
- Training and comparing **KNN**, **Linear SVM**, **Random Forest**, and **MLP (neural network)** classifiers.
- Evaluating models with confusion matrices, classification reports, precision-recall curves, and ROC curves — the metrics that actually matter when one class is rare.

## Dataset

The dataset is the [Credit Card Fraud Detection dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud) (European cardholders, September 2013), containing 284,807 transactions, of which only 492 (0.17%) are fraudulent.

Columns:
- **V1–V28**: Anonymized features produced by a PCA transformation of the original transaction data.
- **Time**: Seconds elapsed between this transaction and the first transaction in the dataset.
- **Amount**: Transaction amount.
- **Class**: Target label — `1` = fraud, `0` = legitimate.

The dataset is **not included in this repository** (it's ~150MB). Download `creditcard.csv` from the Kaggle link above and place it in a local `data/` folder before running anything.

## Project Structure

```
.
├── fraud_detection.ipynb     # Main notebook: EDA, preprocessing, models, evaluation
├── balance_data.py           # Precomputes an ADASYN-resampled training set and pickles it
├── prepare_for_notebook.py   # Helper to load the pickled resampled data outside the notebook
├── requirements.txt          # Python dependencies
└── data/                     # Place creditcard.csv here (not tracked in git)
```

## Installation

1. **Clone the repository**:
    ```bash
    git clone https://github.com/Abood-arc/fraud-detection-ml-.git
    cd fraud-detection-ml-
    ```

2. **Set up the environment**:
    ```bash
    python3 -m venv env
    source env/bin/activate   # On Windows: env\Scripts\activate
    pip install -r requirements.txt
    ```

3. **Get the data**:
    Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it at `data/creditcard.csv`.

4. **Run Jupyter Notebook**:
    ```bash
    jupyter notebook
    ```

## Data Preparation

1. **EDA**: Class distribution, per-feature histograms/KDEs split by class, and time/amount distributions for fraud vs. legitimate transactions are visualized in the notebook.

2. **Feature pruning**: Columns `V8`, `V23`, `V27`, and `V28` are dropped — their fraud/normal distributions overlap too heavily to be useful for separating the classes.

3. **Class imbalance handling**:
   - **ADASYN** (Adaptive Synthetic Sampling) is used to oversample the minority (fraud) class. Because ADASYN over the full dataset is slow, it's precomputed once by `balance_data.py` and cached to `pickle/train_data_resampled.pkl` / `pickle/train_data_labels_resampled.pkl`. The notebook loads these pickles rather than recomputing ADASYN on every run.
   - As an alternative to resampling, several models are also trained with **class weighting** (e.g. `class_weight={1: 10, 0: 1}`), which penalizes missed fraud cases more heavily without altering the training data itself.

4. **Feature scaling**: Features are standardized (zero mean, unit variance) using statistics computed from the full dataset, applied consistently across train/test/validation splits.

5. **Splits**: The data is split into training (80%), test, and validation sets, with test/validation built from the remaining 20% (≈14%/6% of the total). This is done both on the original imbalanced data and in parallel on the ADASYN-resampled training data, so results can be compared directly against the *same* untouched test set.

> Note: ADASYN is only ever applied to the training set — the test and validation sets always remain in their original, untouched (imbalanced) distribution, since that's what reflects reality.

## Models Implemented

| Model | Notes |
|---|---|
| **K-Nearest Neighbors (KNN)** | k=5, trained on the original (imbalanced) data. |
| **Linear SVM** | Trained on both the original and ADASYN-resampled data; swept across regularization strength (`C`) and class-weight values to study the precision/recall trade-off. |
| **Random Forest** | Trained on both the original and ADASYN-resampled data; swept across `n_estimators` and class weights. |
| **MLP (Multilayer Perceptron)** | Trained on both the original and ADASYN-resampled data, comparing `sgd` and `adam` optimizers and different hidden-layer sizes. |

Each model is evaluated identically so the impact of resampling, class weighting, and hyperparameters can be compared apples-to-apples.

## Evaluation

Standard accuracy is misleading on a dataset that's 99.8% one class, so the notebook focuses on:

- **Confusion matrix**: raw and normalized, via a reusable `plot_confusion_matrix` helper.
- **Classification report**: precision, recall, and F1 per class.
- **Precision-Recall curve**: the primary curve for judging performance on the rare (fraud) class.
- **ROC curve**: included alongside PR curves for a fuller picture of each model's trade-offs.

## How to Use

1. Place `creditcard.csv` in `data/`.
2. (Optional) Run `python balance_data.py` to regenerate the ADASYN-resampled pickle files, or skip this if you already have a `pickle/` directory with cached results.
3. Open and run `fraud_detection.ipynb` top to bottom to reproduce the EDA, preprocessing, training, and evaluation steps.
4. Modify hyperparameters or add new models directly in the notebook — each section is self-contained per model.
