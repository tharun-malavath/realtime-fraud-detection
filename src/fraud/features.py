"""Point-in-time behavioural features, computed one transaction at a time.

The IEEE-CIS data has no customer ID. Top competition solutions approximated one from the card,
the billing address and the day the card was first used:  uid = card1 | addr1 | (day - D1).
We use the same key, but unlike most notebooks we only ever look at a client's PAST transactions,
so every feature here can be computed live, at the moment a payment arrives.

Training replays history through exactly this class, and so does the API: no train/serve skew.
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DAY = 86_400
ONLINE_FEATURES = [
    "uid_tx_before", "uid_amt_mean", "uid_amt_std", "amt_to_uid_mean", "amt_zscore_uid",
    "uid_count_1h", "uid_count_24h", "uid_count_7d", "uid_amt_sum_24h", "uid_secs_since_last",
    "uid_new_email", "uid_new_device", "uid_n_emails", "uid_n_devices", "uid_distinct_products_7d",
    "card1_count_1h", "card1_count_24h", "card1_n_uids_7d", "amt_cents", "hour",
    "uid_confirmed_fraud_before",
]


def client_key(card1, addr1, transaction_dt, d1) -> str:
    """card1 | addr1 | day the card was first seen. Missing parts become 'na'."""
    first_day = "na" if d1 is None or (isinstance(d1, float) and math.isnan(d1)) else int(transaction_dt // DAY - d1)
    a = "na" if addr1 is None or (isinstance(addr1, float) and math.isnan(addr1)) else int(addr1)
    return f"{int(card1)}|{a}|{first_day}"


@dataclass
class Client:
    recent: deque = field(default_factory=deque)       # (ts, amount, product) within 7 days
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    last_ts: float | None = None
    emails: set = field(default_factory=set)
    devices: set = field(default_factory=set)
    fraud_known_at: list = field(default_factory=list)  # times at which confirmed-fraud labels became known


class FeatureStore:
    """label_delay_days: how long after a payment its fraud label (chargeback / analyst decision) arrives.
    Confirmed fraud on a client is a strong signal, but only once that label actually exists."""

    def __init__(self, label_delay_days: float = 7.0):
        self.clients: dict[str, Client] = {}
        self.cards: dict[int, deque] = {}                  # card1 -> (ts, uid) within 7 days
        self.label_delay = label_delay_days * DAY

    def confirm_fraud(self, uid: str, known_at: float):
        """Label feedback: a past transaction of this client was confirmed as fraud at time known_at."""
        bisect.insort(self.clients.setdefault(uid, Client()).fraud_known_at, known_at)

    @staticmethod
    def _missing(v) -> bool:
        return v is None or (isinstance(v, float) and math.isnan(v))

    def update(self, tx: dict) -> dict:
        """Features for this transaction from the client's past, then add it to the history."""
        ts, amt = float(tx["TransactionDT"]), float(tx["TransactionAmt"])
        uid = client_key(tx["card1"], tx.get("addr1"), ts, tx.get("D1"))
        c = self.clients.setdefault(uid, Client())
        while c.recent and ts - c.recent[0][0] > 7 * DAY:
            c.recent.popleft()
        card = self.cards.setdefault(int(tx["card1"]), deque())
        while card and ts - card[0][0] > 7 * DAY:
            card.popleft()
        std = math.sqrt(c.m2 / (c.n - 1)) if c.n > 1 else float("nan")
        email, device = tx.get("P_emaildomain"), tx.get("DeviceInfo")
        f = {
            "uid_tx_before": c.n,
            "uid_amt_mean": c.mean if c.n else float("nan"),
            "uid_amt_std": std,
            "amt_to_uid_mean": amt / c.mean if c.n and c.mean > 0 else float("nan"),
            "amt_zscore_uid": (amt - c.mean) / std if c.n > 1 and std > 0 else float("nan"),
            "uid_count_1h": sum(1 for r in c.recent if ts - r[0] <= 3_600),
            "uid_count_24h": sum(1 for r in c.recent if ts - r[0] <= DAY),
            "uid_count_7d": len(c.recent),
            "uid_amt_sum_24h": sum(r[1] for r in c.recent if ts - r[0] <= DAY),
            "uid_secs_since_last": ts - c.last_ts if c.last_ts is not None else float("nan"),
            "uid_new_email": float(c.n > 0 and not self._missing(email) and email not in c.emails),
            "uid_new_device": float(c.n > 0 and not self._missing(device) and device not in c.devices),
            "uid_n_emails": len(c.emails),
            "uid_n_devices": len(c.devices),
            "uid_distinct_products_7d": len({r[2] for r in c.recent}),
            "card1_count_1h": sum(1 for r in card if ts - r[0] <= 3_600),
            "card1_count_24h": sum(1 for r in card if ts - r[0] <= DAY),
            "card1_n_uids_7d": len({r[1] for r in card}),
            "amt_cents": round(amt - math.floor(amt), 3),
            "hour": int(ts // 3_600 % 24),
            "uid_confirmed_fraud_before": bisect.bisect_right(c.fraud_known_at, ts),
        }
        # update history (Welford running mean/variance)
        c.recent.append((ts, amt, tx.get("ProductCD")))
        c.n += 1
        d = amt - c.mean
        c.mean += d / c.n
        c.m2 += d * (amt - c.mean)
        c.last_ts = ts
        if not self._missing(email):
            c.emails.add(email)
        if not self._missing(device):
            c.devices.add(device)
        card.append((ts, uid))
        f["_uid"] = uid
        return f


STORE_INPUTS = ["TransactionDT", "TransactionAmt", "card1", "addr1", "D1", "P_emaildomain", "DeviceInfo", "ProductCD"]


def records(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    present = [c for c in cols if c in df.columns]
    return df[present].astype(object).where(df[present].notna(), None).to_dict("records")


def replay(df: pd.DataFrame, store: FeatureStore | None = None, labels: np.ndarray | None = None
           ) -> tuple[np.ndarray, FeatureStore]:
    """Run a time-ordered history through the store and return the online features (float32 matrix).

    If labels are given, each fraud is fed back to the store `label_delay_days` after it happened,
    exactly as a chargeback would arrive in production.
    """
    if not df["TransactionDT"].is_monotonic_increasing:
        raise ValueError("transactions must be in time order (point-in-time features)")
    store = store or FeatureStore()
    out = np.empty((len(df), len(ONLINE_FEATURES)), dtype=np.float32)
    for i, r in enumerate(records(df, STORE_INPUTS)):
        f = store.update(r)
        out[i] = [f[k] for k in ONLINE_FEATURES]
        if labels is not None and labels[i] == 1:
            store.confirm_fraud(f["_uid"], float(r["TransactionDT"]) + store.label_delay)
    return out, store
