# Data layout

Due to Kaggle licensing, this repo does not include the dataset.

Place the IEEE-CIS files here:

data/raw/train_transaction.csv
data/raw/train_identity.csv
data/raw/test_transaction.csv
data/raw/test_identity.csv

After `python main.py preprocess --config configs/default.yaml`, you will have:

data/processed/train.parquet
data/processed/val.parquet
data/processed/test.parquet

Synthetic data (generated) goes to:
data/synth/synthetic_fraud.parquet
