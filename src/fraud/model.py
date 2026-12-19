"""Model, evaluation metrics, cost-based threshold and the rules baseline."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REVIEW_COST = 5.0          # USD per alert an analyst has to look at

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=256, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.4, reg_lambda=1.0, n_jobs=2, verbose=-1, seed=0)


def train(X, y, X_val=None, y_val=None, rounds: int = 2000, feature_names=None) -> lgb.Booster:
    dtrain = lgb.Dataset(X, y, feature_name=feature_names or "auto", free_raw_data=True)
    if X_val is None:
        return lgb.train(PARAMS, dtrain, num_boost_round=rounds)
    dval = lgb.Dataset(X_val, y_val, reference=dtrain)
    return lgb.train({**PARAMS, "metric": "auc"}, dtrain, num_boost_round=rounds, valid_sets=[dval],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def expected_cost(y, amount, alert) -> float:
    """Missed fraud costs the payment amount; every alert costs one review."""
    y, amount, alert = np.asarray(y), np.asarray(amount), np.asarray(alert, bool)
    return float(amount[(y == 1) & ~alert].sum() + REVIEW_COST * alert.sum())


def choose_threshold(y, scores, amount) -> float:
    cands = np.unique(np.quantile(scores, np.linspace(0.80, 0.9995, 500)))
    return float(cands[int(np.argmin([expected_cost(y, amount, scores >= t) for t in cands]))])


def recall_at_alert_rate(y, scores, rate: float) -> float:
    k = max(1, int(round(rate * len(scores))))
    top = np.argsort(-scores, kind="stable")[:k]
    return float(np.asarray(y)[top].sum() / max(np.asarray(y).sum(), 1))


def evaluate(y, scores, amount, threshold: float) -> dict:
    y, scores, amount = np.asarray(y), np.asarray(scores), np.asarray(amount)
    alert = scores >= threshold
    tp = int(((y == 1) & alert).sum())
    total_fraud = float(amount[y == 1].sum())
    return {"transactions": int(len(y)), "frauds": int(y.sum()), "alerts": int(alert.sum()),
            "alerts_per_1000": round(1000 * alert.mean(), 2),
            "precision": tp / max(int(alert.sum()), 1), "recall": tp / max(int(y.sum()), 1),
            "roc_auc": float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else None,
            "pr_auc": float(average_precision_score(y, scores)) if y.sum() else None,
            "recall_at_1pct_alerts": recall_at_alert_rate(y, scores, 0.01),
            "recall_at_3pct_alerts": recall_at_alert_rate(y, scores, 0.03),
            "fraud_usd_total": total_fraud, "fraud_usd_caught": float(amount[(y == 1) & alert].sum()),
            "net_saving_usd": total_fraud - expected_cost(y, amount, alert)}


def rules_baseline(online: dict[str, np.ndarray], amount: np.ndarray) -> np.ndarray:
    """What a typical hand-written rules engine flags."""
    return (((online["amt_to_uid_mean"] > 5) & (amount > 100)) | (online["uid_new_device"] == 1)
            | (online["uid_count_1h"] >= 3) | (online["uid_confirmed_fraud_before"] > 0)).astype(float)
