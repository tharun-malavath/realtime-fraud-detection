# Real-Time Card Fraud Detection

A fraud scoring service trained and tested on **590,540 real card-not-present transactions** from the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) dataset (Vesta Corporation, 6 months, 3.5% fraud). Every feature is computed the way it would have to be in production: one payment at a time, using only what was known at that moment, including fraud labels that arrive a week late.

![feature ablation](reports/ablation.png)

## Why I built it this way

Most notebooks on this dataset score well by computing statistics over the *whole* dataset, future included. That's fine for a leaderboard and useless for a real payment, which has to be scored in milliseconds with only the past available. So I set three rules:

1. **Time-based evaluation only.** Train on days 0–119, pick the threshold on days 120–136, test on days 137–182. Nothing is shuffled.
2. **Point-in-time features.** The data has no customer ID, so I rebuild one the way the competition's top solutions did: card + billing address + the day the card was first seen. A feature store then keeps each client's history: spending, velocity, devices, email domains, cards shared between clients. Training replays history through the **same class** the API uses. A check on the last week confirms the live features are identical to the training ones for 100% of 17,752 transactions.
3. **Labels arrive late.** A fraud only becomes known about a week later (chargeback, analyst review). The store receives that feedback 7 days after the payment, and the weekly retraining experiment uses only labels that existed on the day of retraining.

## Results (test window: days 137–182, 129,692 transactions, 4,418 frauds)

| Model | ROC-AUC | PR-AUC | Fraud caught if analysts review 1% of payments |
|---|---|---|---|
| LightGBM on the raw Vesta features | 0.908 | 0.541 | 25.8% |
| + live behavioural features | 0.911 | 0.539 | 25.5% |
| **+ delayed fraud feedback** | **0.957** | **0.699** | **27.6%** |

With 3% of payments reviewed, the final model catches **62%** of fraud.

**The behavioural features barely help on their own,** because Vesta's 339 anonymised V-columns already encode a lot of history. **The fraud feedback helps a lot.** In this data, 1.4% of payments come from a client who already had a fraud confirmed at least a week earlier, and **56% of those payments are fraud** (against 2.7% for everyone else). Those payments make up 23% of all fraud. A rule-free model picks this up from one feature, and it's the most important feature by gain.

### Against a rules engine
Rules: amount over 5x the client's average, new device, 3+ payments in an hour, or a client with known fraud.

| | Model (cost-optimal threshold) | Rules engine |
|---|---|---|
| Fraud caught (recall) | **87.6%** | 39.5% |
| Alerts that are fraud (precision) | **21.4%** | 16.4% |
| Fraud dollars stopped | **$583k of $674k** | $231k |
| Net saving after $5 per review | **$493k** | $178k |

The cost-optimal threshold reviews 14% of payments, because a missed fraud averages about $150 and a review costs $5. A real team would cap the alert volume, which is why the table above also shows recall at 1% and 3% of payments reviewed.

### Drift and retraining
![weekly AUC](reports/weekly_auc.png)

- **The frozen model holds up reasonably well:** its weekly AUC ranges from 0.939 to 0.966.
- **Input drift is small:** PSI stays under 0.1 for the monitored features, except `D1` in the first test week (0.10).
- **Retraining every week**, with only labels that were already 7 days old, **beat the frozen model in all 7 weeks**, by 0.4 AUC points on average and by 0.9 in the worst week.
- **So:** drift here is slow, but weekly retraining is a cheap, consistent win.

### Speed
- **Feature store:** 34 µs per transaction (217,850 clients tracked).
- **Streaming replay of the last week:** about **5,000 transactions per second** on a 2-core laptop, features plus model, in micro-batches.
- **Full pipeline:** 12 minutes, including 10 LightGBM fits.

## Run it

```bash
pip install -r requirements.txt
python scripts/get_data.py   # needs a Kaggle account that accepted the competition rules (see the script)
make run                     # full pipeline on the real data: ~15 min, results in reports/metrics.json
make quick                   # same without the weekly retraining: ~5 min
make test                    # 11 tests, run on synthetic data with the same columns
make api                     # FastAPI at http://127.0.0.1:8000/docs: POST /score, POST /feedback, GET /metrics
make stack                   # optional: Redpanda (Kafka) + API + consumer + Prometheus in Docker
```

No Kaggle account? `make demo` runs the whole pipeline on a small synthetic dataset with the same columns. The numbers will be meaningless, but every step runs.

## How it's organised

```
src/fraud/
  data.py        loads and joins the two CSVs; Encoder fitted on the training window only (works on one payment too)
  features.py    point-in-time FeatureStore: client key, velocity, spend profile, new device/email, delayed fraud feedback
  model.py       LightGBM, cost-based threshold, recall at an alert budget, rules baseline
  monitoring.py  PSI (missing values count as their own bin, so a field going missing shows up as drift)
  stream.py      in-memory and Kafka buses, micro-batched Scorer with Prometheus metrics
  pipeline.py    everything above, end to end -> reports/metrics.json, reports/*.png, artifacts/
  api.py         scoring service with alert reasons and a feedback endpoint for chargebacks
  synthetic.py   fake data with the IEEE-CIS columns, for tests and CI
deploy/          Dockerfile, docker-compose (Redpanda, API, consumer, Prometheus)
```

## Honest notes
- The big jump from fraud feedback partly reflects how this dataset is labelled: fraud clusters heavily on clients. In production, the matching control is "watch accounts with confirmed fraud", which banks do. But I'd want to confirm how much of the gain carries over to a different labelling policy.
- The client key is an approximation. Two people can share card + address + start day, and one person can have several keys.
- I tuned nothing on the test window. LightGBM parameters are standard ones from the start, and the threshold comes from the validation window. There's still only one dataset and one time period.
- The Kafka path has the same interface as the tested in-memory bus, but CI doesn't run a broker.
- The data isn't in this repo: the competition rules don't allow redistributing it.
