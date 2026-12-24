# Elliptic Transaction Monitoring Demo

**Can a model flag rare suspicious patterns—and show us when those patterns
change?**

This local demo runs a frozen machine-learning model against historical
Elliptic Bitcoin transactions, serves predictions through FastAPI, and streams
service and model-monitoring metrics to Grafana.

> This demo replays historical data. It is not connected to the live Bitcoin
> network, and a model flag is a prompt for review—not proof of wrongdoing.

For a plain-language walkthrough of the model and demo, see
[the project explanation](explanation.md).

## The result—and the warning

The selected XGBoost model with training-only SMOTE achieved **85.17% precision
and 72.11% recall** on the labelled test period at a threshold of 0.55. But the
overall score hides a major change over time: recall fell from **85.12%** in
steps 35–42 to **1.78%** in steps 43–49. At step 43, the model caught **0 of 24**
labelled illicit transactions.

![Precision, recall, F1, and labelled illicit rows by test time step; performance drops sharply after step 42.](docs/images/tree_per_step_performance.png)

The project is a useful example of why monitoring a model over time matters as
much as measuring one aggregate score. This model is not suitable for
unattended operational decisions.

## What you can explore

- Send a transaction's anonymized feature values to the prediction API.
- Watch prediction volume, latency, errors, and flagged share in Grafana.
- Compare recent feature distributions with the training reference using PSI.
- Send delayed labels to see rolling precision and recall update—without
  changing the frozen model.
- Replay a short sample or all 16,670 labelled test transactions through the
  same HTTP API path.

## Run locally

### Before you start

You need Docker with Compose, Python 3.11, the Elliptic dataset, and the
project's frozen model bundle.

1. Download the [Elliptic dataset from Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
   and extract the CSV files into `elliptic_bitcoin_dataset/`.
2. Place `xgboost_smote_frozen.joblib` in `models/` at the repository root.
   The model bundle is not stored in Git; obtain it separately with the project
   files.

### Start the services

From the repository root, install the API and replay dependencies and prepare
the monitoring reference:

```bash
python -m pip install -r app/requirements-api.txt
python scripts/build_drift_reference.py
```

Start the API, Prometheus, and Grafana:

```bash
docker compose -f app/docker-compose.yml up --build -d
```

In a second terminal, replay a short sample of historical transactions:

```bash
python scripts/replay.py --limit 500 --delay-seconds 0.01
```

Open [Grafana](http://localhost:3000) and choose the **Elliptic monitoring**
dashboard. The local demo login is `admin` / `admin`. The API health endpoint is
[localhost:8000/health](http://localhost:8000/health), and Prometheus is at
[localhost:9090](http://localhost:9090).

To replay all 16,670 labelled test transactions, run `python scripts/replay.py`
without `--limit`. Stop the local services with:

```bash
docker compose -f app/docker-compose.yml down
```

Change the Grafana password before sharing the instance. This Compose setup is
for local demonstration, not production deployment.

## What the dashboard shows

- Prediction volume and predicted flagged share
- Prediction latency and API errors
- Feature-distribution drift
- Precision and recall after replayed labels are sent to the feedback endpoint

These are demo monitoring signals. Drift does not measure prediction accuracy,
and replayed labels are used only for monitoring—not to change the frozen model.

## How it fits together

```text
Historical Elliptic rows
        ↓ replay
FastAPI prediction endpoint
        ↓ metrics                 ↓ delayed labels
    Prometheus  ← scrape — API — feedback → rolling quality gauges
        ↓
     Grafana
```

The model uses 165 anonymized features and a frozen decision threshold. The
transaction data is split chronologically, and the demo sends only feature
values to `/predict`; labels are sent afterward to `/feedback` for monitoring.
See [the project explanation](explanation.md) for the full methodology,
evaluation details, API contract, and known limitations.

## Important limitations

- The input is historical and may not reflect current transaction patterns.
- Unlabelled transactions are unknown, not confirmed licit.
- Features are anonymised and should not be given speculative real-world
  meanings.
- A positive model prediction is not proof of illicit activity.
- The model's performance drops sharply in later test periods, so it is not
  suitable for unattended operational use.
