# Elliptic Illicit-Transaction Detection

A research prototype comparing tabular and graph models on the historical
Elliptic Bitcoin transaction dataset. It also serves predictions through
FastAPI and demonstrates historical replay monitoring with Prometheus and
Grafana. This is **not** a live Bitcoin feed or a production crime-detection
system; a flagged transaction is a review priority, not proof of wrongdoing.

The dataset is not included because of its size. Download the Elliptic Data Set
from Kaggle and place its CSV files in `elliptic_bitcoin_dataset/`.

Project documentation:

- [Final report](docs/final_report.md)

For more information, see the
[project repository on GitHub](https://github.com/aqi-stuck/Illicit_Transaction_Detection_on_Blockchain_Data_Using_Machine_Learning).
The presentation recording will be added later.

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

Average precision on the validation period was the main model/configuration
selection metric. The tuned XGBoost search was a custom six-fit grid (three
depth values by two learning rates), not `GridSearchCV` or k-fold
cross-validation; candidates used validation early stopping. The 0.55 decision
threshold was selected separately by validation F1.

The GCN was re-evaluated using separate graph snapshots capped at each
validation and test time step. All nodes within a step are still evaluated as a
batch, not transaction by transaction. The tree already uses neighbourhood
features, and the comparison does not isolate why the GCN performed worse. The
tree test results were known before GCN development, so this comparison was
**not fully blind**.

See [`09_gcn_tree_comparison.ipynb`](notebooks/week6_gcn_explainability/09_gcn_tree_comparison.ipynb)
for the executed comparison and further limitations.

## Relationship to the source paper and project contribution

This is a follow-on engineering project built on the Elliptic dataset and problem introduced by Weber et al. (2019), not a reproduction. The paper already reports the step-43 dark-market shutdown and a post-event decline across methods. Our selected XGBoost + SMOTE model independently shows a severe, model-specific drop: recall goes from 0.8512 in steps 35-42 to 0.0178 in steps 43-49, catching 0 of 24 labelled illicit rows at step 43. Our additional work includes a three-way temporal protocol, explicit comparison of boosted trees and imbalance treatments, and a FastAPI + Prometheus/Grafana historical-replay monitoring prototype. Numerically, unweighted XGBoost test F1 was 0.8066 versus the paper RF F1 0.788, but our validation-selected XGBoost + SMOTE scored 0.781; do not describe the selected model as beating the paper. These are not head-to-head scores because features, splits and selection differ. See the [final report](docs/final_report.md); source paper: [Weber et al. (2019)](https://arxiv.org/abs/1908.02591).

## Test performance over time

At its fixed validation-selected threshold of 0.55, the XGBoost + SMOTE model
showed a sharp performance drop in the later test steps:

| Test window | Illicit caught | Recall | F1 |
|---|---:|---:|---:|
| Steps 35–42 | 778 / 914 | 0.8512 | 0.8876 |
| Steps 43–49 | 3 / 169 | 0.0178 | 0.0243 |

At step 43, the model caught 0 of 24 labelled illicit transactions. Window
scores pool transaction counts rather than averaging individual step scores.
The source paper identifies a sudden dark-market shutdown at step 43 and links it to poorer post-event results. Our model-specific collapse aligns with that account; the project measures the failure but has no independent event annotation to verify the mechanism.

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

To start the complete local Compose stack, including its own Ubuntu Grafana:

```bash
docker compose -f app/docker-compose.yml up --build
```

On the WSL demo machine described below, use the Windows Grafana instance
instead and do not start a second Grafana. After confirming the system Docker
daemon owns `/run/docker.sock`, start only the API and Prometheus:

```bash
/usr/bin/docker -H unix:///run/docker.sock compose -f app/docker-compose.yml up -d --no-build api prometheus
/usr/bin/docker -H unix:///run/docker.sock compose -f app/docker-compose.yml restart prometheus
```

The Prometheus scrape interval is 5 seconds. The provisioned dashboard refreshes
every 5 seconds and uses 30-second traffic/latency rate windows. If using the
separate Windows Grafana dashboard, set those same refresh and query-window
values there; the repository dashboard configuration does not automatically
change dashboards stored in the Windows Grafana instance.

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

The default command attempts all 16,670 labelled test rows. Start with a small
smoke replay instead:

```bash
python scripts/replay.py --limit 5
```

For the Grafana smoke demo, first confirm Prometheus has scraped the API
successfully; this provides the baseline counter sample:

```bash
curl -fsS http://127.0.0.1:9090/api/v1/targets
```

Then replay 500 rows with only light pacing:

```bash
python scripts/replay.py --limit 500 --delay-seconds 0.01
```

The explicit delay adds only about five seconds across those 500 rows. The
replay prints progress every 100 rows; Grafana updates after Prometheus scrapes
the API.

The prediction request sends feature values only. After each response, the
replay reports the delayed true outcome to the separate `POST /feedback`
endpoint so the API can update its rolling precision and recall gauges. Results
(including local true labels) are still saved to `outputs/replay_predictions.csv`.
Use `--delay-seconds 0.05` to slow the simulated stream, or `--no-feedback` to
keep labels out of the API entirely.

The five-row replay and a separate 500-request monitoring smoke replay have
been recorded. The local project checklist also marks the full 16,670-row API
replay and backup screen capture complete. Those full-run artifacts are not in
this checkout, so they cannot be independently inspected here; direct model
scoring alone is not evidence that the full API and feedback path succeeded.

### WSL host with two Docker daemons

On the demo machine, Snap Docker and system Docker run concurrently; the Docker
CLI currently points to Snap while the running API and Prometheus belong to
system Docker. The daemons can overwrite each other's bridge forwarding rules,
so a healthy API may still be unreachable from Prometheus. Do not start a
second Compose stack on the same ports or restart either daemon during a demo.

`scripts/ensure_demo_network.sh` and `configs/systemd/elliptic-demo-network.*`
provide a host-specific persistent reconciliation timer. Every 30 seconds it
detects the running demo API and Prometheus, clears stale entries from its own
`ELLIPTIC_DEMO` chain, and allows only their bridge traffic to API port 8000.
It fails closed if it cannot identify one of each process or their shared
bridge. This does not resolve the competing Docker socket or migrate workloads.
The service requires systemd, root privileges, Linux iptables, and the
project's current container process commands. Review the files before
installation; first change to the repository root in WSL:

```bash
set -e
cd "/mnt/d/manjaro_files/projects(progress)/ilicit transaction bitcoin ml/Illicit_Transaction_Detection_on_Blockchain_Data_Using_Machine_Learning"
test -f configs/systemd/elliptic-demo-network.timer
sudo install -o root -g root -m 0755 scripts/ensure_demo_network.sh /usr/local/sbin/elliptic-demo-network
sudo install -o root -g root -m 0644 configs/systemd/elliptic-demo-network.service /etc/systemd/system/elliptic-demo-network.service
sudo install -o root -g root -m 0644 configs/systemd/elliptic-demo-network.timer /etc/systemd/system/elliptic-demo-network.timer
sudo systemctl daemon-reload
sudo systemctl enable --now elliptic-demo-network.timer
sudo systemctl start elliptic-demo-network.service
systemctl status elliptic-demo-network.timer --no-pager
sudo iptables -S ELLIPTIC_DEMO
curl -fsS http://127.0.0.1:9090/api/v1/targets
```

Wait for a Prometheus scrape and verify the `illicit-tx-api` target is `up`.
The timer only repairs forwarding for already-running services; it does not
start the API or Prometheus. Installing again overwrites those three installed
files, so inspect any existing files first.

The troubleshooting session added two one-off rules directly to
`DOCKER-USER` for API `172.22.0.2` and Prometheus `172.22.0.3`. After confirming
the timer's `ELLIPTIC_DEMO` chain is active and the target is `up`, remove only
those old rules:

```bash
if sudo iptables -C DOCKER-USER -i br-f8526d48bfdf -o br-f8526d48bfdf -s 172.22.0.3 -d 172.22.0.2 -p tcp --dport 8000 -j ACCEPT 2>/dev/null; then
  sudo iptables -D DOCKER-USER -i br-f8526d48bfdf -o br-f8526d48bfdf -s 172.22.0.3 -d 172.22.0.2 -p tcp --dport 8000 -j ACCEPT
fi
if sudo iptables -C DOCKER-USER -i br-f8526d48bfdf -o br-f8526d48bfdf -s 172.22.0.2 -d 172.22.0.3 -p tcp --sport 8000 -m conntrack --ctstate ESTABLISHED -j ACCEPT 2>/dev/null; then
  sudo iptables -D DOCKER-USER -i br-f8526d48bfdf -o br-f8526d48bfdf -s 172.22.0.2 -d 172.22.0.3 -p tcp --sport 8000 -m conntrack --ctstate ESTABLISHED -j ACCEPT
fi
```

To uninstall this timer later, run:

```bash
sudo systemctl disable --now elliptic-demo-network.timer
sudo iptables -D DOCKER-USER -j ELLIPTIC_DEMO
sudo iptables -F ELLIPTIC_DEMO
sudo iptables -X ELLIPTIC_DEMO
sudo rm /etc/systemd/system/elliptic-demo-network.service /etc/systemd/system/elliptic-demo-network.timer /usr/local/sbin/elliptic-demo-network
sudo systemctl daemon-reload
```

Do not flush `DOCKER-USER` or Docker-managed chains.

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
FastAPI test error was sent through the running app and verified in Sentry; it
was not a production incident. The repository's Sentry tests check
configuration offline and do not reproduce that live event.

The GitHub Actions workflow is configured to run the test suite and build (but
not publish) the API image on pushes and pull requests. Since the real frozen
model is generated locally and is not checked into Git, CI creates a disposable
synthetic bundle only for the Docker build and health-check step. That
placeholder is not used for project evaluation or deployment.

## Tests and remaining demo work

Run the automated checks from the repository root with:

```bash
python -m pytest -q
```

The 25 test modules cover data splitting, model/evaluation logic, API behavior,
replay, and monitoring. Most model-related tests use small synthetic examples;
they do not retrain the full project model. `tests/test_load_data.py` is
currently a TODO placeholder and does not provide data-loader test coverage.

Still outstanding: rehearse the final presentation/demo and verify Grafana
notification delivery. The alert rule itself did enter its firing state during
the 500-request historical smoke replay.
