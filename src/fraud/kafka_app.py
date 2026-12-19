"""Kafka mode (needs a broker: docker compose -f deploy/docker-compose.yml up -d).

python -m fraud.kafka_app produce   # publish the last 7 days of data/raw to the `transactions` topic
python -m fraud.kafka_app consume   # score them live; Prometheus metrics on :8001

Not run in CI (there is no broker there); the same Scorer is tested through InMemoryBus.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
from prometheus_client import start_http_server

from .data import Encoder, load
from .features import records
from .stream import KafkaBus, Scorer, consume, replay_to_bus

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"


def main():  # pragma: no cover
    bus = KafkaBus()
    enc = Encoder.from_dict(json.loads((ART / "encoder.json").read_text()))
    if (sys.argv[1:] or ["consume"])[0] == "produce":
        df = load(ROOT / "data" / "raw")
        last = df[df.day >= df.day.max() - 6]
        n = sum(replay_to_bus(records(last.iloc[i:i + 2000], enc.columns + ["TransactionID", "TransactionDT"]), bus)
                for i in range(0, len(last), 2000))
        print(f"published {n:,} transactions")
        return
    meta = json.loads((ART / "meta.json").read_text())
    scorer = Scorer(lgb.Booster(model_file=str(ART / "model.txt")), enc,
                    pickle.loads((ART / "feature_store.pkl").read_bytes()), meta["threshold"])
    start_http_server(8001, registry=scorer.registry)
    scored, tps = consume(bus, scorer)
    print(f"scored {len(scored):,} transactions, {sum(s['alert'] for s in scored):,} alerts, {tps:,.0f} tx/s")


if __name__ == "__main__":
    main()
