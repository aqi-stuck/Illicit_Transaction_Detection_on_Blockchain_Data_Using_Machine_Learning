# Elliptic Illicit-Transaction Detection

Can machine learning help investigators prioritize Bitcoin transactions for
review? This research project explores that question using the historical
[Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).
It compares conventional tabular classifiers with a graph neural network and
demonstrates how predictions can be served and monitored.

> **Important:** this is a research prototype using historical data, not a live
> Bitcoin feed or a production crime-detection system. A model flag is a review
> priority—not proof of wrongdoing.

**Project links:** [Final report](docs/final_report.md) ·
[GitHub repository](https://github.com/aqi-stuck/Illicit_Transaction_Detection_on_Blockchain_Data_Using_Machine_Learning) ·
[Source paper by Weber et al. (2019)](https://arxiv.org/abs/1908.02591)

The presentation deck and recording are supplied separately; they are not in
this GitHub checkout.

## What the project does

- Uses a chronological split: training on time steps 1–31, validation on
  32–34, and testing on 35–49.
- Compares tabular models, imbalance treatments, and a graph convolutional
  network (GCN).
- Serves model predictions through FastAPI.
- Replays historical test transactions through the API and displays prediction,
  delayed-feedback, and input-drift metrics in Prometheus and Grafana.

The replay is a demonstration of the monitoring pipeline. It is not streaming
current blockchain activity.

## Main finding

The validation-selected XGBoost + SMOTE model had these recorded results on the
labelled test period:

| Metric | XGBoost + SMOTE | GCN |
|---|---:|---:|
| Precision | 0.8517 | 0.4249 |
| Recall | 0.7211 | 0.2770 |
| F1 | 0.7810 | 0.3354 |
| PR-AUC | 0.7999 | 0.3330 |

The overall results hide a major temporal weakness. At its fixed
validation-selected threshold, XGBoost + SMOTE recall fell from **0.8512** in
test steps 35–42 to **0.0178** in steps 43–49. At step 43, it caught 0 of 24
labelled illicit transactions. The source paper discusses a dark-market
shutdown at that point; this project measures its model’s decline but does not
independently verify the cause. See the [final report](docs/final_report.md) for
the complete results and limitations.

## Run the demo

### Requirements and data

You will need Docker with Compose, Python 3.11, the Elliptic dataset, and the
frozen model bundle.

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
   and extract its CSV files into `elliptic_bitcoin_dataset/`.
2. Obtain `models/xgboost_smote_frozen.joblib` from the separately supplied
   project artifacts. It is too large to be stored in Git. If it was not
   supplied, generate it by running
   [`07_imbalance_mlp_tuning.ipynb`](notebooks/week5_imbalance_mlp/07_imbalance_mlp_tuning.ipynb)
   in the full project environment.

### Start and replay

From the repository root, install the API/replay dependencies and build the
training-period drift reference:

```bash
python -m pip install -r app/requirements-api.txt
python scripts/build_drift_reference.py
```

Start the API, Prometheus, and Grafana:

```bash
docker compose -f app/docker-compose.yml up --build -d
```

In another terminal, send a quick 500-row historical replay with delayed label
feedback:

```bash
python scripts/replay.py --limit 500 --delay-seconds 0.01
```

Open [Grafana](http://localhost:3000) and select the **Elliptic monitoring**
dashboard (`admin` / `admin` for the local demo). The API is at
[localhost:8000](http://localhost:8000/health), and Prometheus is at
[localhost:9090](http://localhost:9090).

To replay the full labelled test period, run `python scripts/replay.py` without
`--limit`; it processes 16,670 rows. To stop the local stack, run:

```bash
docker compose -f app/docker-compose.yml down
```

Change the Grafana demo password before sharing the running instance. The
Compose setup and dashboard are intended for local demonstration, not
production deployment.

## Reproducibility and limitations

- The dataset and frozen model bundle are not stored in this repository; the
  demo requires both as described above.
- Unknown dataset labels are not treated as licit.
- Features are anonymised, and the results do not establish the meaning of
  individual features or the cause of a detected shift.
- The selected model’s severe late-period recall decline makes it unsuitable
  for unattended use.
- PSI is a feature-distribution shift signal, not an accuracy measure.
- The GCN evaluates nodes in time-step graph snapshots; this is not
  transaction-by-transaction live graph inference.
- The comparison is not fully blind: the tree test results were known before
  later GCN analysis, and these models and splits are not a head-to-head
  reproduction of the source paper.

For implementation details, experiments, and methodology, see the
[final report](docs/final_report.md) and the linked notebooks.
