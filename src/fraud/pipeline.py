"""End-to-end run on the IEEE-CIS data.

  1. load 590k real card-not-present transactions (6 months), sorted by time
  2. replay them through the point-in-time feature store (with 7-day delayed fraud labels)
  3. time-based split: train on days 0-119, tune on days 120-136, test on days 137-182 (no shuffling)
  4. ablation: raw Vesta features -> + live behavioural features -> + delayed label feedback
  5. cost-based alert threshold, comparison with a rules engine
  6. drift: weekly PSI and AUC of a frozen model vs. one retrained every week with only the labels available then
  7. streaming replay of the last week through the live scorer (throughput + train/serve parity check)

    python -m fraud.pipeline                 # full run, ~15 min on a laptop
    python -m fraud.pipeline --skip-retrain  # ~5 min
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import model as M
from .data import Encoder, load
from .features import ONLINE_FEATURES, FeatureStore, records, replay
from .monitoring import psi
from .stream import InMemoryBus, Scorer, consume, replay_to_bus

ROOT = Path(__file__).resolve().parents[2]
WATCH = ["TransactionAmt", "card1", "C1", "C13", "D1", "uid_count_24h", "amt_to_uid_mean", "uid_new_device"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT))
    ap.add_argument("--train-end", type=int, default=120)
    ap.add_argument("--valid-end", type=int, default=137)
    ap.add_argument("--label-delay-days", type=float, default=7.0)
    ap.add_argument("--stream-days", type=int, default=7)
    ap.add_argument("--skip-retrain", action="store_true")
    ap.add_argument("--nrows", type=int, help="only for quick experiments")
    a = ap.parse_args(argv)
    out = Path(a.out)
    for d in ("reports", "artifacts"):
        (out / d).mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # 1. data
    df = load(Path(a.raw), a.nrows)
    y, day, amount = df["isFraud"].to_numpy(np.int8), df["day"].to_numpy(), df["TransactionAmt"].to_numpy(np.float64)
    tr, va, te = day < a.train_end, (day >= a.train_end) & (day < a.valid_end), day >= a.valid_end
    rows = lambda mask: np.flatnonzero(mask)              # noqa: E731  (index arrays keep copies small)
    report = {"data": {"transactions": int(len(df)), "fraud_rate": float(y.mean()), "days": int(day.max() + 1),
                       "train": [0, a.train_end], "valid": [a.train_end, a.valid_end], "test": [a.valid_end, int(day.max() + 1)],
                       "test_transactions": int(te.sum()), "test_frauds": int(y[te].sum())}}
    print(f"{len(df):,} transactions over {day.max() + 1} days, fraud rate {y.mean():.2%}")

    # 2. encode raw fields (fitted on the training window only) + replay the live features
    enc = Encoder().fit(df[tr])
    X_raw = enc.transform(df)
    t0 = time.time()
    X_on, store = replay(df, FeatureStore(a.label_delay_days), labels=y)
    report["feature_store"] = {"clients": len(store.clients), "replay_seconds": round(time.time() - t0, 1),
                               "per_transaction_us": round((time.time() - t0) / len(df) * 1e6, 1)}
    print(f"feature store: {len(store.clients):,} clients, {report['feature_store']['replay_seconds']} s")
    stream_start = int(day.max()) + 1 - a.stream_days
    stream_df = df[day >= stream_start].copy()
    history_df = df[day < stream_start][["TransactionDT", "TransactionAmt", "card1", "addr1", "D1",
                                         "P_emaildomain", "DeviceInfo", "ProductCD"]].copy()
    del df
    gc.collect()
    names = enc.columns + ONLINE_FEATURES
    X = np.hstack([X_raw, X_on])
    del X_raw, X_on
    gc.collect()
    sub = lambda mask, idx: X[np.ix_(rows(mask), idx)]   # noqa: E731  one copy of exactly the block needed
    n_raw = len(enc.columns)
    feedback_col = n_raw + ONLINE_FEATURES.index("uid_confirmed_fraud_before")
    sets = {"raw Vesta features": list(range(n_raw)),
            "+ live behavioural features": [i for i in range(len(names)) if i != feedback_col],
            "+ delayed fraud feedback": list(range(len(names)))}

    # 3-4. ablation on the time split
    ablation, booster, cols = {}, None, None
    for name, idx in sets.items():
        t0 = time.time()
        b = M.train(sub(tr, idx), y[tr], sub(va, idx), y[va], feature_names=[names[i] for i in idx])
        gc.collect()
        p_te = b.predict(sub(te, idx), num_iteration=b.best_iteration)
        ablation[name] = {"features": len(idx), "trees": b.best_iteration, "train_seconds": round(time.time() - t0),
                          "test_roc_auc": M.evaluate(y[te], p_te, amount[te], 1.0)["roc_auc"],
                          "test_pr_auc": M.evaluate(y[te], p_te, amount[te], 1.0)["pr_auc"],
                          "recall_at_1pct_alerts": M.recall_at_alert_rate(y[te], p_te, 0.01)}
        print(f"{name:32s} AUC {ablation[name]['test_roc_auc']:.4f}  PR-AUC {ablation[name]['test_pr_auc']:.4f}")
        booster, cols = b, idx
        gc.collect()
    report["ablation"] = ablation

    # 5. threshold on the validation window, evaluate on test, compare with rules
    p_va = booster.predict(sub(va, cols), num_iteration=booster.best_iteration)
    p_te = booster.predict(sub(te, cols), num_iteration=booster.best_iteration)
    thr = M.choose_threshold(y[va], p_va, amount[va])
    online_te = {k: X[te, n_raw + i] for i, k in enumerate(ONLINE_FEATURES)}
    report["threshold"] = thr
    report["test_model"] = M.evaluate(y[te], p_te, amount[te], thr)
    report["test_rules"] = M.evaluate(y[te], M.rules_baseline(online_te, amount[te]), amount[te], 0.5)
    imp = pd.Series(booster.feature_importance("gain"), index=[names[i] for i in cols]).sort_values(ascending=False)
    report["top_features_by_gain"] = (imp.head(15) / imp.sum()).round(4).to_dict()

    # 6. drift and retraining, week by week over the test period
    weeks = list(range(a.valid_end, int(day.max()) + 1, 7))
    weekly, ref_scores = [], p_va
    for w in weeks:
        wk = (day >= w) & (day < w + 7)
        if wk.sum() == 0 or y[wk].sum() == 0:
            continue
        p_static = booster.predict(sub(wk, cols), num_iteration=booster.best_iteration)
        row = {"week_start_day": int(w), "transactions": int(wk.sum()), "frauds": int(y[wk].sum()),
               "auc_frozen_model": float(M.evaluate(y[wk], p_static, amount[wk], 1.0)["roc_auc"]),
               "score_psi": psi(ref_scores, p_static),
               **{f"psi_{c}": psi(X[tr, names.index(c)], X[wk, names.index(c)]) for c in WATCH}}
        if not a.skip_retrain:
            known = day < w - a.label_delay_days          # only labels that exist on day w
            b_w = M.train(sub(known, cols), y[known], rounds=booster.best_iteration)
            gc.collect()
            row["auc_retrained_weekly"] = float(M.evaluate(y[wk], b_w.predict(sub(wk, cols)), amount[wk], 1.0)["roc_auc"])
            del b_w
            gc.collect()
        weekly.append(row)
        print(f"week from day {w}: frozen AUC {row['auc_frozen_model']:.4f}"
              + (f"  retrained {row['auc_retrained_weekly']:.4f}" if "auc_retrained_weekly" in row else ""))
    report["weekly"] = weekly

    # 7. streaming replay of the last days through the live scorer
    s_store = FeatureStore(a.label_delay_days)
    replay(history_df, s_store, labels=y[day < stream_start])
    scorer = Scorer(booster, enc, s_store, thr)
    bus = InMemoryBus()
    for i in range(0, len(stream_df), 2000):
        replay_to_bus(records(stream_df.iloc[i:i + 2000], enc.columns + ["TransactionID", "TransactionDT"]), bus)
    scored, tps = consume(bus, scorer)
    streamed = np.array([[s["features"][k] for k in ONLINE_FEATURES if k != "uid_confirmed_fraud_before"] for s in scored], np.float32)
    replayed = sub(day >= stream_start, [n_raw + i for i, k in enumerate(ONLINE_FEATURES) if k != "uid_confirmed_fraud_before"])
    same = np.isclose(streamed, replayed, equal_nan=True, rtol=1e-5, atol=1e-4).all(axis=1).mean()
    p_stream = np.array([s["score"] for s in scored])
    report["stream"] = {"events": len(scored), "throughput_tx_per_s": round(tps), "latency_ms_per_tx": round(1000 / tps, 3),
                        "identical_live_features_vs_training_replay": float(same),
                        "auc_on_streamed_week": M.evaluate(y[day >= stream_start], p_stream, amount[day >= stream_start], 1.0)["roc_auc"]}
    print(f"stream: {len(scored):,} events at {tps:,.0f} tx/s; features identical to training replay for {same:.2%}")

    # artifacts for the API
    booster.save_model(str(out / "artifacts" / "model.txt"), num_iteration=booster.best_iteration)
    (out / "artifacts" / "encoder.json").write_text(json.dumps(enc.to_dict()))
    (out / "artifacts" / "meta.json").write_text(json.dumps({"threshold": thr, "label_delay_days": a.label_delay_days,
                                                             "features": [names[i] for i in cols]}, indent=2))
    with open(out / "artifacts" / "feature_store.pkl", "wb") as f:
        pickle.dump(scorer.store, f)
    report["total_minutes"] = round((time.time() - t_start) / 60, 1)
    (out / "reports" / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    from .plots import make_plots
    make_plots(report, out / "reports")
    t, r = report["test_model"], report["test_rules"]
    print(f"\nTEST (days {a.valid_end}+): model AUC {t['roc_auc']:.4f} | precision {t['precision']:.1%} recall {t['recall']:.1%} "
          f"| rules precision {r['precision']:.1%} recall {r['recall']:.1%} | {report['total_minutes']} min")
    return report


if __name__ == "__main__":
    main()
