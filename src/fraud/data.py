"""Loading the IEEE-CIS Fraud Detection data (Vesta Corporation, Kaggle competition).

Expected files in data/raw/:  train_transaction.csv  and  train_identity.csv
(test_* files have no labels, so they are not used). Get them with:  python scripts/get_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["TransactionID", "isFraud", "TransactionDT"]


def load(raw_dir: Path, nrows: int | None = None) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    head = pd.read_csv(raw_dir / "train_transaction.csv", nrows=1)
    dtypes = {c: np.float32 for c in head.columns if c[0] in "VCD" and c[1:].isdigit()}
    tx = pd.read_csv(raw_dir / "train_transaction.csv", dtype=dtypes, nrows=nrows)
    idn = pd.read_csv(raw_dir / "train_identity.csv")
    df = tx.merge(idn, on="TransactionID", how="left")
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    return df.assign(day=(df["TransactionDT"] // 86_400).astype(np.int32))


class Encoder:
    """Turns raw transaction fields into a float32 matrix. Text columns get integer codes ranked by
    frequency in the TRAINING window only (unseen values -> -1), so the API can encode a single
    payment exactly like training did."""

    def fit(self, df: pd.DataFrame) -> "Encoder":
        self.columns = [c for c in df.columns if c not in ID_COLS + ["day"]]
        self.text = [c for c in self.columns if not pd.api.types.is_numeric_dtype(df[c])]
        self.maps = {c: {v: i for i, v in enumerate(df[c].value_counts().index)} for c in self.text}
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(df), len(self.columns)), dtype=np.float32)
        for j, c in enumerate(self.columns):
            if c not in df:
                out[:, j] = np.nan
            elif c in self.maps:
                codes = df[c].map(self.maps[c])
                out[:, j] = np.where(df[c].isna(), np.nan, codes.fillna(-1)).astype(np.float32)
            else:
                out[:, j] = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        return out

    def transform_records(self, recs: list[dict]) -> np.ndarray:
        return self.transform(pd.DataFrame.from_records(recs))

    def to_dict(self) -> dict:
        return {"columns": self.columns, "text": self.text, "maps": {c: list(m) for c, m in self.maps.items()}}

    @classmethod
    def from_dict(cls, d: dict) -> "Encoder":
        e = cls()
        e.columns, e.text = d["columns"], d["text"]
        e.maps = {c: {v: i for i, v in enumerate(vals)} for c, vals in d["maps"].items()}
        return e
