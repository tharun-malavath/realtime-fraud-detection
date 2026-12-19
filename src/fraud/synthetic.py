"""A small fake dataset with the same columns as IEEE-CIS, for tests and CI.

The Kaggle competition rules don't allow redistributing the real rows, so the repository ships
this generator instead. Nothing here is real data; it only has to exercise every code path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EMAILS = ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "outlook.com", None]
DEVICES = ["Windows", "iOS Device", "MacOS", "SM-G960U", "Trident/7.0", None]


def make(n: int = 20_000, days: int = 30, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_clients = n // 6
    card1 = rng.integers(1000, 18000, n_clients)
    addr1 = rng.choice([204.0, 299.0, 315.0, 325.0, 330.0, np.nan], n_clients)
    first_day = rng.integers(-300, days, n_clients)
    email = rng.choice(len(EMAILS), n_clients)
    device = rng.choice(len(DEVICES), n_clients)
    bad = rng.random(n_clients) < 0.03                  # compromised clients
    who = rng.integers(0, n_clients, n)
    ts = np.sort(rng.uniform(86_400, (days + 1) * 86_400, n))
    day = ts // 86_400
    fraud = bad[who] & (day >= np.maximum(first_day[who], 1) + rng.integers(0, 10, n))
    amt = np.round(np.where(fraud, rng.lognormal(5.0, 0.8, n), rng.lognormal(3.8, 0.9, n)), 2)
    df = pd.DataFrame({
        "TransactionID": np.arange(2_987_000, 2_987_000 + n), "isFraud": fraud.astype(int), "TransactionDT": ts.astype(int),
        "TransactionAmt": amt, "ProductCD": rng.choice(["W", "C", "H", "R", "S"], n, p=[.7, .1, .08, .07, .05]),
        "card1": card1[who], "card2": rng.choice([321.0, 111.0, 555.0, np.nan], n), "card3": 150.0,
        "card4": rng.choice(["visa", "mastercard", "discover"], n), "card5": rng.choice([226.0, 224.0, 166.0], n),
        "card6": rng.choice(["debit", "credit"], n), "addr1": addr1[who], "addr2": 87.0,
        "dist1": np.where(rng.random(n) < .5, rng.exponential(30, n), np.nan),
        "P_emaildomain": [EMAILS[(e + f * 3) % len(EMAILS)] for e, f in zip(email[who], fraud)],
        "D1": (day - first_day[who]).astype(float),
    })
    for i in range(1, 15):
        df[f"C{i}"] = rng.poisson(1 + 3 * fraud * (i in (1, 13)), n).astype(float)
    for i in range(2, 16):
        df[f"D{i}"] = np.where(rng.random(n) < .5, rng.integers(0, 400, n), np.nan).astype(float)
    for i in range(1, 10):
        df[f"M{i}"] = rng.choice(["T", "F", None], n)
    for i in range(1, 21):
        df[f"V{i}"] = (rng.random(n) + fraud * (i % 4 == 0)).astype(float)
    has_id = rng.random(n) < 0.3 + 0.4 * fraud
    idn = pd.DataFrame({"TransactionID": df.TransactionID[has_id].to_numpy(),
                        "id_01": rng.choice([-5.0, 0.0, -10.0], has_id.sum()),
                        "DeviceType": rng.choice(["desktop", "mobile"], has_id.sum()),
                        "DeviceInfo": [DEVICES[(d + 2 * f) % len(DEVICES)] for d, f in zip(device[who][has_id], fraud[has_id])]})
    return df, idn


def write(raw_dir: Path, **kw) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    tx, idn = make(**kw)
    tx.to_csv(raw_dir / "train_transaction.csv", index=False)
    idn.to_csv(raw_dir / "train_identity.csv", index=False)
    return raw_dir


if __name__ == "__main__":
    print(write(Path(__file__).resolve().parents[2] / "data" / "demo"))
