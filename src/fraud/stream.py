"""Live scoring: event bus -> point-in-time features -> model -> alert, with Prometheus metrics.

InMemoryBus is used for replays and tests. KafkaBus has the same interface for a real broker
(deploy/docker-compose.yml starts Redpanda).
"""
from __future__ import annotations

import json
import os
import time
from collections import deque
from typing import Iterator

import numpy as np
from prometheus_client import CollectorRegistry, Counter, Histogram

from .data import Encoder
from .features import ONLINE_FEATURES, FeatureStore


class InMemoryBus:
    def __init__(self):
        self.q: deque = deque()

    def publish(self, event: dict):
        self.q.append(json.dumps(event, default=float))

    def consume(self) -> Iterator[dict]:
        while self.q:
            yield json.loads(self.q.popleft())


class KafkaBus:  # pragma: no cover - needs a broker
    def __init__(self, topic: str = "transactions", bootstrap: str | None = None, group: str = "fraud-scorer"):
        from confluent_kafka import Consumer, Producer
        bs = bootstrap or os.environ["KAFKA_BOOTSTRAP"]
        self.topic = topic
        self.producer = Producer({"bootstrap.servers": bs})
        self.consumer = Consumer({"bootstrap.servers": bs, "group.id": group, "auto.offset.reset": "earliest"})
        self.consumer.subscribe([topic])

    def publish(self, event: dict):
        self.producer.produce(self.topic, key=str(event.get("card1")), value=json.dumps(event, default=float))
        self.producer.poll(0)

    def consume(self, idle_timeout: float = 5.0) -> Iterator[dict]:
        self.producer.flush()
        last = time.time()
        while time.time() - last < idle_timeout:
            msg = self.consumer.poll(0.5)
            if msg is None or msg.error():
                continue
            last = time.time()
            yield json.loads(msg.value())


class Scorer:
    def __init__(self, model, encoder: Encoder, store: FeatureStore, threshold: float,
                 registry: CollectorRegistry | None = None):
        self.model, self.encoder, self.store, self.threshold = model, encoder, store, threshold
        self.registry = registry or CollectorRegistry()
        self.m_tx = Counter("fraud_transactions_total", "Transactions scored", registry=self.registry)
        self.m_alert = Counter("fraud_alerts_total", "Alerts raised", registry=self.registry)
        self.m_lat = Histogram("fraud_scoring_seconds", "Features + model time per transaction", registry=self.registry,
                               buckets=(.0002, .0005, .001, .002, .005, .01, .02, .05, .1))

    def score_batch(self, events: list[dict]) -> list[dict]:
        """Features are still built one event at a time, in order; only the model call is batched."""
        t0 = time.perf_counter()
        online = [self.store.update(e) for e in events]
        X = np.hstack([self.encoder.transform_records(events),
                       np.array([[f[k] for k in ONLINE_FEATURES] for f in online], dtype=np.float32)])
        p = self.model.predict(X)
        per_event = (time.perf_counter() - t0) / max(len(events), 1)
        for _ in events:
            self.m_lat.observe(per_event)
        alerts = p >= self.threshold
        self.m_tx.inc(len(events))
        self.m_alert.inc(int(alerts.sum()))
        return [{"TransactionID": e.get("TransactionID"), "score": float(s), "alert": bool(a), "features": f}
                for e, s, a, f in zip(events, p, alerts, online)]


def replay_to_bus(records: list[dict], bus) -> int:
    for r in records:
        bus.publish(r)
    return len(records)


def consume(bus, scorer: Scorer, batch_size: int = 1000) -> tuple[list[dict], float]:
    out, batch, t0 = [], [], time.perf_counter()
    for ev in bus.consume():
        batch.append(ev)
        if len(batch) >= batch_size:
            out += scorer.score_batch(batch)
            batch = []
    if batch:
        out += scorer.score_batch(batch)
    elapsed = time.perf_counter() - t0
    return out, (len(out) / elapsed if elapsed else 0.0)
