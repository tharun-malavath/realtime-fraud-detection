import json

from fastapi.testclient import TestClient


def test_pipeline_end_to_end(pipeline_out):
    out, r = pipeline_out
    assert set(r["ablation"]) == {"raw Vesta features", "+ live behavioural features", "+ delayed fraud feedback"}
    assert r["test_model"]["roc_auc"] > 0.8
    assert r["stream"]["identical_live_features_vs_training_replay"] == 1.0
    assert r["weekly"] and "auc_retrained_weekly" in r["weekly"][0]
    for f in ("model.txt", "encoder.json", "meta.json", "feature_store.pkl"):
        assert (out / "artifacts" / f).exists()
    assert (out / "reports" / "ablation.png").exists() and (out / "reports" / "metrics.json").exists()


def test_api_scores_explains_and_takes_feedback(pipeline_out, monkeypatch):
    out, _ = pipeline_out
    import fraud.api as api
    monkeypatch.setattr(api, "ART", out / "artifacts")
    api.scorer.cache_clear()
    c = TestClient(api.app)
    assert c.get("/health").json()["status"] == "ok"
    base = {"card1": 4242, "addr1": 325.0, "ProductCD": "W", "P_emaildomain": "gmail.com", "DeviceInfo": "Windows"}
    t0 = 40 * 86_400
    first = c.post("/score", json={**base, "TransactionID": 1, "TransactionDT": t0, "TransactionAmt": 25.0, "D1": 0}).json()
    assert 0 <= first["fraud_score"] <= 1
    fb = c.post("/feedback", json={"card1": 4242, "addr1": 325.0, "D1": 0, "TransactionDT": t0, "confirmed_at": t0 + 3600}).json()
    assert fb["status"] == "recorded"
    later = c.post("/score", json={**base, "TransactionID": 2, "TransactionDT": t0 + 7200, "TransactionAmt": 900.0,
                                   "D1": 0, "DeviceInfo": "iOS Device"}).json()
    assert later["fraud_score"] >= first["fraud_score"]
    assert "fraud_transactions_total" in c.get("/metrics").text
    assert c.post("/score", json={**base, "TransactionID": 3, "TransactionDT": t0, "TransactionAmt": -5}).status_code == 422
