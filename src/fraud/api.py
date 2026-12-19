"""Scoring service.   uvicorn fraud.api:app   ->   http://127.0.0.1:8000/docs

Run `python -m fraud.pipeline` first: it writes the model, encoder and a warm feature store to artifacts/.
"""
from __future__ import annotations

import json
import os
import pickle
from functools import lru_cache
from pathlib import Path

import lightgbm as lgb
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from .data import Encoder
from .features import FeatureStore, client_key
from .stream import Scorer

ART = Path(os.getenv("FRAUD_ARTIFACTS", Path(__file__).resolve().parents[2] / "artifacts"))
app = FastAPI(title="Real-time fraud scoring (IEEE-CIS)", version="0.2.0")


class Transaction(BaseModel):
    """The core fields are required; any other raw IEEE-CIS field (C1..C14, D2.., M1.., V1.., id_.., ...) may be sent too."""
    model_config = ConfigDict(extra="allow")
    TransactionID: int
    TransactionDT: float = Field(ge=0)
    TransactionAmt: float = Field(gt=0)
    card1: int
    ProductCD: str | None = None
    addr1: float | None = None
    D1: float | None = None
    P_emaildomain: str | None = None
    DeviceInfo: str | None = None


class Feedback(BaseModel):
    card1: int
    addr1: float | None = None
    D1: float | None = None
    TransactionDT: float
    confirmed_at: float


@lru_cache
def scorer() -> Scorer:
    if not (ART / "model.txt").exists():
        raise HTTPException(503, "No model yet: run `python -m fraud.pipeline` first")
    meta = json.loads((ART / "meta.json").read_text())
    enc = Encoder.from_dict(json.loads((ART / "encoder.json").read_text()))
    store_file = ART / "feature_store.pkl"
    store = pickle.loads(store_file.read_bytes()) if store_file.exists() else FeatureStore(meta["label_delay_days"])
    return Scorer(lgb.Booster(model_file=str(ART / "model.txt")), enc, store, meta["threshold"])


def reasons(f: dict) -> list[str]:
    r = []
    if f["uid_confirmed_fraud_before"] > 0:
        r.append("this client already had confirmed fraud")
    if f["uid_new_device"]:
        r.append("new device for this client")
    if f["uid_new_email"]:
        r.append("new email domain for this client")
    if f["amt_to_uid_mean"] == f["amt_to_uid_mean"] and f["amt_to_uid_mean"] > 4:
        r.append(f"amount {f['amt_to_uid_mean']:.1f}x the client's average")
    if f["uid_count_1h"] >= 2:
        r.append(f"{int(f['uid_count_1h'])} earlier payments in the last hour")
    return r


@app.get("/health")
def health():
    s = scorer()
    return {"status": "ok", "threshold": s.threshold, "clients_known": len(s.store.clients)}


@app.post("/score")
def score(tx: Transaction):
    r = scorer().score_batch([tx.model_dump()])[0]
    return {"TransactionID": tx.TransactionID, "fraud_score": round(r["score"], 5), "alert": r["alert"],
            "reasons": reasons(r["features"]) if r["alert"] else []}


@app.post("/feedback")
def feedback(fb: Feedback):
    """Report a confirmed fraud (e.g. a chargeback) so the client's next payments are scored with it."""
    uid = client_key(fb.card1, fb.addr1, fb.TransactionDT, fb.D1)
    scorer().store.confirm_fraud(uid, fb.confirmed_at)
    return {"client": uid, "status": "recorded"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(scorer().registry), media_type=CONTENT_TYPE_LATEST)
