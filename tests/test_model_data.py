import numpy as np
import pandas as pd

from fraud.data import Encoder
from fraud.model import choose_threshold, evaluate, expected_cost, recall_at_alert_rate
from fraud.monitoring import psi


def test_encoder_is_fit_on_training_only_and_handles_unseen_values():
    train = pd.DataFrame({"TransactionID": [1, 2, 3], "isFraud": [0, 0, 1], "TransactionDT": [1, 2, 3],
                          "ProductCD": ["W", "W", "C"], "TransactionAmt": [1.0, 2.0, 3.0]})
    enc = Encoder().fit(train)
    X = enc.transform(pd.DataFrame({"ProductCD": ["W", "C", "H", None], "TransactionAmt": [5, 6, 7, 8]}))
    assert X[:, enc.columns.index("ProductCD")].tolist()[:3] == [0, 1, -1]
    assert np.isnan(X[3, enc.columns.index("ProductCD")])
    again = Encoder.from_dict(enc.to_dict())
    assert np.array_equal(again.transform_records([{"ProductCD": "C", "TransactionAmt": 1}]),
                          enc.transform_records([{"ProductCD": "C", "TransactionAmt": 1}]))


def test_threshold_is_never_worse_than_no_model():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.04, 20_000)
    scores = np.clip(y * 0.5 + rng.random(20_000) * 0.6, 0, 1)
    amt = rng.lognormal(4, 1, 20_000)
    t = choose_threshold(y, scores, amt)
    assert expected_cost(y, amt, scores >= t) <= expected_cost(y, amt, np.zeros_like(y, bool))
    m = evaluate(y, scores, amt, t)
    assert 0 < m["precision"] <= 1 and m["roc_auc"] > 0.8 and m["net_saving_usd"] > 0


def test_recall_at_alert_rate_and_psi():
    y = np.array([0] * 98 + [1, 1])
    s = np.arange(100) / 100
    assert recall_at_alert_rate(y, s, 0.02) == 1.0
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.05 and psi(a, rng.normal(1, 1, 5000)) > 0.25
    with_nans = np.where(rng.random(5000) < 0.5, np.nan, a)
    assert psi(a, with_nans) > 0.25            # a column suddenly going missing is drift too
