# Dataset Documentation

## Dataset Overview

This project uses the Credit Card Fraud Detection dataset, containing 284,807 transactions with 30 numerical input features and a binary target variable.

- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Input features: `Time`, `V1`–`V28`, and `Amount`
- Target: `Class` (0 = Legitimate, 1 = Fraudulent)

## Dataset Availability

The original dataset is not included in this GitHub repository because of its file size.

To reproduce the experiments, obtain the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the downloaded CSV file at:

`data/raw/creditcard.csv`

## Processed Data

The processed dataset splits are stored locally in:

`data/processed/splits/`

Expected files:

- `train.csv`
- `validation.csv`
- `test.csv`
- `split_metadata.json`
- `split_summary.csv`

The split metadata and summary files are included in this repository for documentation and reproducibility. The large CSV split files are excluded from Git.

## Data Split

| Dataset | Transactions |
|---|---:|
| Training | 199,391 |
| Validation | 42,688 |
| Testing | 42,728 |
| Total | 284,807 |

## Important Notes

- The original dataset must be downloaded separately.
- The raw dataset and processed CSV splits are excluded from Git.
- The final trained model is available in the `models/optimized/` directory.
- The deployed application can use the packaged model without requiring the original dataset.
