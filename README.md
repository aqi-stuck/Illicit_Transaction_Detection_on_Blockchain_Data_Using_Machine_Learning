# Illicit_Transaction_Detection_on_Blockchain_Data_Using_Machine_Learning
The dataset is not included because of its size. Download the Elliptic Data Set from Kaggle and place the CSV files in elliptic_bitcoin_dataset/.

## Recorded test results: GCN vs XGBoost

On labelled transactions from steps 35–49 (16,670 transactions, including
1,083 illicit), the validation-selected XGBoost + SMOTE model and the
validation-selected GCN had these recorded test results:

| Metric | XGBoost + SMOTE | GCN |
|---|---:|---:|
| Threshold | 0.55 | 0.90 |
| Precision | 0.8517 | 0.4249 |
| Recall | 0.7211 | 0.2770 |
| F1 | 0.7810 | 0.3354 |
| PR-AUC | 0.7999 | 0.3330 |
| ROC-AUC | 0.9406 | 0.8479 |
| Illicit transactions detected | 781 | 300 |

The locally saved API bundle (`models/xgboost_smote_frozen.joblib`) was run once
against all 16,670 labelled test rows; its metrics match the recorded Week 5
table at the table's precision. Treat this persisted bundle as the reference for
deployment and these reproduced results. The earlier Week 5 in-memory estimator
was not archived, so its bit-for-bit identity cannot be established. The Week 5
tuning notebook now saves the fitted estimator before test evaluation, and
notebook 12 loads that bundle rather than fitting another model.

The GCN was re-evaluated using separate graph snapshots capped at each
validation and test time step. All nodes within a step are still evaluated as a
batch, not transaction by transaction. The tree already uses neighbourhood
features, and the comparison does not isolate why the GCN performed worse. The
tree test results were known before GCN development, so this comparison was
**not fully blind**.

See [`09_gcn_tree_comparison.ipynb`](notebooks/week6_gcn_explainability/09_gcn_tree_comparison.ipynb)
for the executed comparison and further limitations.

## Test performance over time

At its fixed validation-selected threshold of 0.55, the XGBoost + SMOTE model
showed a sharp performance drop in the later test steps:

| Test window | Illicit caught | Recall | F1 |
|---|---:|---:|---:|
| Steps 35–42 | 778 / 914 | 0.8512 | 0.8876 |
| Steps 43–49 | 3 / 169 | 0.0178 | 0.0243 |

At step 43, the model caught 0 of 24 labelled illicit transactions. Window
scores pool transaction counts rather than averaging individual step scores.
The plot shows a performance change but does not establish its cause.

See [`11_temporal_performance.ipynb`](notebooks/week6_gcn_explainability/11_temporal_performance.ipynb)
for the plot and details.

## Build the inference container

The API image uses a smaller, runtime-only dependency list than the notebook
environment. From the repository root:

```bash
docker build -f app/Dockerfile -t elliptic-api .
docker run --rm -p 8000:8000 elliptic-api
```

The frozen model bundle must exist at
`models/xgboost_smote_frozen.joblib` before building the real-model image. It is
saved by notebook 07 when the validation-selected estimator is fitted; notebook
12 reuses it without retraining. The local Compose stack was exercised with
historical API replays; this verifies the local demo setup, not a production
deployment.

To start the local API, Prometheus, and Grafana together:

```bash
docker compose -f app/docker-compose.yml up --build
```

The services are bound to localhost: API `http://localhost:8000`, Prometheus
`http://localhost:9090`, Grafana `http://localhost:3000` (local demo login:
`admin` / `admin`). Set `GRAFANA_ADMIN_PASSWORD` before starting if the
instance will be shared. Grafana's Prometheus datasource is provisioned
automatically, along with a dashboard in the **Elliptic monitoring** folder and
a high-feature-drift alert rule. The dashboard is defined in
`app/grafana/dashboards/elliptic-monitoring.json`; its file provider is
`app/grafana/provisioning/dashboards/dashboards.yml`.

With the API running and the Elliptic CSVs in `elliptic_bitcoin_dataset/`, replay
the labelled test transactions in chronological order:

```bash
python scripts/replay.py
```

The prediction request sends feature values only. After each response, the
replay reports the delayed true outcome to the separate `POST /feedback`
endpoint so the API can update its rolling precision and recall gauges. Results
(including local true labels) are still saved to `outputs/replay_predictions.csv`.
Use `--limit 5` for a small smoke test, `--delay-seconds 0.05` to slow the
simulated stream, or `--no-feedback` to keep labels out of the API entirely.

The API also computes a Population Stability Index (PSI) drift score from the
rolling window of recent requests and exposes the worst feature as the
`illicit_drift_psi` gauge. The reference summary is built from training steps
1–31:

```bash
python scripts/build_drift_reference.py
```

The API loads `configs/drift_reference.json` at startup; if the file is missing,
drift tracking is disabled while predictions keep working. See
`notebooks/week8_monitoring/10_drift_monitoring.ipynb` for verification.

Delayed outcome feedback updates three Prometheus gauges over a rolling window
of 500 labelled outcomes (configurable with `FEEDBACK_WINDOW_SIZE`):
`illicit_rolling_precision`, `illicit_rolling_recall`, and
`illicit_rolling_window_size`. Labels arrive after prediction and never change
the frozen model. See
`notebooks/week8_monitoring/11_precision_recall_monitoring.ipynb` for a
simulated replay check against scikit-learn.

`illicit_prediction_errors_total` counts prediction-pipeline failures
(`422` feature errors and `503` model failures) and is verified in
`notebooks/week8_monitoring/12_error_counter.ipynb`. Schema-validation
rejections happen before the prediction endpoint and are not included.

A Grafana high-drift alert is provisioned in
`app/grafana/provisioning/alerting/high-drift.yml`: it checks the worst
feature PSI every 20 seconds and triggers when PSI is above 0.25 for one
minute, after the 500-request window fills. During a 500-request historical
smoke replay, the worst-feature PSI reached 27.63 and the rule entered the
firing state. This verifies rule evaluation against that shifted replay, not
live production behavior or notification delivery. External notifications
require a configured Grafana contact point. Tests check the dashboard and alert
provisioning configuration.

Sentry error monitoring is enabled when `SENTRY_DSN` is set; otherwise the SDK
is disabled and the API remains usable offline. Set `SENTRY_ENVIRONMENT` to
label events (defaults to `local`). Tracing samples 100% locally and defaults
to 10% in other environments; override this with `SENTRY_TRACES_SAMPLE_RATE`.
Warnings and errors are captured as logs, errors can create Sentry issues, and
default PII collection is disabled. For deployment, provide `SENTRY_DSN`,
`SENTRY_ENVIRONMENT=production`, and `SENTRY_RELEASE` through the hosting
platform's environment or secret configuration; Compose passes these through
to the API. The DSN is a secret—never commit it. FastAPI and Starlette
integrations are initialized before the API app is constructed. A controlled
FastAPI error has been sent through the running app and verified in Sentry.

The GitHub Actions workflow is configured to run the test suite and build (but
not publish) the API image on pushes and pull requests. Since the real frozen
model is generated locally and is not checked into Git, CI creates a disposable
synthetic bundle only for the Docker build and health-check step. That
placeholder is not used for project evaluation or deployment.
