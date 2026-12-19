import numpy as np
import pandas as pd
import pytest

from fraud.features import ONLINE_FEATURES, FeatureStore, client_key, replay

H, D = 3_600, 86_400


def tx(ts, amt, card1=1234, addr1=325.0, d1=None, email="gmail.com", device="Windows"):
    d1 = ts // D if d1 is None else d1          # first seen on day 0
    return {"TransactionDT": ts, "TransactionAmt": amt, "card1": card1, "addr1": addr1, "D1": d1,
            "P_emaildomain": email, "DeviceInfo": device, "ProductCD": "W"}


def test_client_key_matches_across_days():
    # same card, same address, D1 grows by one each day -> same client
    assert client_key(1234, 325.0, 10 * D, 10) == client_key(1234, 325.0, 11 * D + 5, 11)
    assert client_key(1234, None, 10 * D, None) == "1234|na|na"


def test_features_only_use_the_past():
    s = FeatureStore()
    f1 = s.update(tx(D, 20))
    assert f1["uid_tx_before"] == 0 and np.isnan(f1["uid_amt_mean"]) and f1["uid_new_device"] == 0
    s.update(tx(D + 600, 30))
    f3 = s.update(tx(D + 1200, 500, device="iOS Device", email="anonymous.com"))
    assert f3["uid_tx_before"] == 2 and f3["uid_count_1h"] == 2 and f3["uid_amt_mean"] == 25
    assert f3["amt_to_uid_mean"] == 20 and f3["uid_new_device"] == 1 and f3["uid_new_email"] == 1


def test_windows_expire():
    s = FeatureStore()
    s.update(tx(D, 20))
    f = s.update(tx(D + 2 * D, 20))
    assert f["uid_count_24h"] == 0 and f["uid_count_7d"] == 1


def test_fraud_feedback_only_counts_once_known():
    s = FeatureStore(label_delay_days=7)
    f = s.update(tx(D, 20))
    s.confirm_fraud(f["_uid"], D + 7 * D)
    assert s.update(tx(D + 3 * D, 20))["uid_confirmed_fraud_before"] == 0     # label not known yet
    assert s.update(tx(D + 8 * D, 20))["uid_confirmed_fraud_before"] == 1     # chargeback arrived


def test_replay_requires_time_order():
    df = pd.DataFrame([tx(2 * D, 10), tx(D, 10)])
    with pytest.raises(ValueError):
        replay(df)


def test_replay_and_live_scoring_give_identical_features(raw_dir):
    from fraud.data import load
    df = load(raw_dir).head(3000)
    batch, _ = replay(df)
    live = FeatureStore()
    cols = ["TransactionDT", "TransactionAmt", "card1", "addr1", "D1", "P_emaildomain", "DeviceInfo", "ProductCD"]
    for i, r in enumerate(df[cols].astype(object).where(df[cols].notna(), None).to_dict("records")):
        f = live.update(r)
        np.testing.assert_allclose([f[k] for k in ONLINE_FEATURES], batch[i], rtol=1e-5, equal_nan=True)
