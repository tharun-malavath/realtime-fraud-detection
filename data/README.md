`data/raw/` holds `train_transaction.csv` and `train_identity.csv` from the IEEE-CIS Fraud Detection
competition on Kaggle (fetched by `python scripts/get_data.py`). They aren't in Git: they're large
(~700 MB) and the competition rules don't allow redistributing them. `make demo` writes a small
synthetic dataset with the same columns to `data/demo/` instead.
