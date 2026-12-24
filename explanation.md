# Project explanation: Elliptic transaction monitoring

This guide explains the project in plain language: what data it uses, how the
models work, what the results mean, how the demo is connected, and what the
system cannot tell us.

## 1. The project in one minute

The project explores whether machine learning can help prioritize historical
Bitcoin transactions for human review. It compares models that read transaction
features with a graph model that also uses transaction relationships. A chosen
model is packaged behind a web API, and a replay tool sends old transactions to
that API so Prometheus and Grafana can show how the service behaves.

```text
Historical transaction data
          ↓
Model training and validation
          ↓
Saved model → FastAPI prediction service
          ↓
Historical replay → Prometheus metrics → Grafana dashboard
```

This is a research and demonstration project—not a live Bitcoin monitor, an
investigation system, or proof that a transaction or person did anything wrong.

## 2. The data

The project uses the [Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).
It represents transactions as nodes in a graph and transfers between
transactions as edges. Each transaction also has 165 anonymized numerical
features.

The dataset is distributed as three CSV files:

- **Features:** one row per transaction, with its ID, time step, and feature
  values.
- **Classes:** transaction IDs and their known class (licit, illicit, or
  unlabelled).
- **Edges:** pairs of transaction IDs connected by a transfer.

It contains 203,769 transactions across 49 ordered time steps. The 165 features
include transaction-level values and values aggregated from neighbors. Some
transactions have known licit or illicit labels; many are unlabelled. An
unlabelled transaction is **unknown**, not automatically licit. Features are
anonymized, so the project cannot reliably explain them as real-world behaviors.

### Why time order matters

Randomly mixing old and new transactions could let information about the future
influence an evaluation of the past. Instead, the project uses consecutive
periods:

| Purpose | Time steps | How they are used |
|---|---|---|
| Training | 1–31 | Fit model parameters and preprocessing |
| Validation | 32–34 | Compare configurations and select a decision threshold |
| Test | 35–49 | Evaluate the selected configuration on a later period |

The test period contains 16,670 labelled transactions, including 1,083 labelled
illicit transactions. The labelled rows are only the known-label subset; they do
not represent every transaction in the dataset.

## 3. What the models do

The task is binary classification. The model receives transaction features and
returns a score; a threshold turns the score into one of two model decisions:

```text
transaction features → model score → licit / flagged for review
```

“Flagged” means the model assigned a score above the chosen threshold. It does
not mean the transaction is confirmed illicit.

### Tabular models

Tabular models treat each transaction as a row of numbers. The project
experimented with logistic regression, random forest, XGBoost, LightGBM, and a
multilayer perceptron. The selected model for the API is XGBoost trained with
SMOTE on the training period.

### What SMOTE means

The known illicit class is smaller than the known licit class. SMOTE addresses
that imbalance by creating synthetic training examples from nearby minority
examples. These synthetic rows are not genuine transactions. SMOTE was applied
only to training data; validation and test data were left unchanged.

### The graph model

A graph convolutional network (GCN) combines a transaction's own features with
information from connected transactions. In this project, it evaluates the
transactions in each time-step graph snapshot as a batch. It is not a live,
transaction-by-transaction graph service.

The comparison does not prove that graph models are inherently worse. The tree
model already receives precomputed neighborhood features, and the project did
not isolate every reason for the GCN's lower recorded test scores.

## 4. How model selection worked

The validation period was used to choose the XGBoost configuration. The main
selection measure was average precision. The decision threshold was then
selected separately using validation F1. The final threshold for the saved
XGBoost + SMOTE model is **0.55**.

The tuned search compared six combinations of tree depth and learning rate.
Each candidate could stop early based on validation results. This was a small
custom search, not a large cross-validation sweep. SMOTE increased the
training-only data from 27,615 rows to 49,110 synthetic-plus-original rows;
validation and test rows were not resampled.

Keeping the test period out of those choices helps make it a more useful
evaluation. However, the original tree test results were known before later GCN
and temporal analyses. Those later comparisons reused the test period, so the
whole project should not be described as a fully blind experiment.

The API uses a saved, frozen model bundle. Predictions and feedback do not
retrain that model. The saved bundle reproduced the recorded Week 5 test
metrics at the published precision, but the original in-memory Week 5 estimator
was not archived; exact, byte-for-byte identity cannot be confirmed.

## 5. How to read the results

The selected XGBoost + SMOTE model and the GCN had these recorded results on the
labelled test period:

| Metric | XGBoost + SMOTE | GCN |
|---|---:|---:|
| Decision threshold | 0.55 | 0.90 |
| Precision | 0.8517 | 0.4249 |
| Recall | 0.7211 | 0.2770 |
| F1 | 0.7810 | 0.3354 |
| Average precision | 0.7999 | 0.3330 |
| ROC-AUC | 0.9406 | 0.8479 |

The numbers are from this project's own evaluation setup; they are not a
head-to-head reproduction of another study.

### Metric definitions

Treat a labelled illicit transaction as the positive class:

- **Precision:** among the transactions the model flagged, the fraction that
  were labelled illicit. Lower precision means more labelled licit examples
  were flagged.
- **Recall:** among labelled illicit transactions, the fraction the model
  flagged. Lower recall means more labelled illicit examples were missed.
- **F1:** a single score that balances precision and recall.
- **Average precision:** summarizes the precision–recall trade-off over many
  score thresholds.
- **ROC-AUC:** summarizes how well the model ranks positive examples above
  negative examples across thresholds.

Accuracy alone could be misleading because licit examples are more common
among known labels. Precision and recall also depend on the chosen threshold:
lowering it may catch more illicit-labelled rows, but usually creates more
false alarms.

### The most important limitation: performance changed over time

The overall test score hides a sharp decline in the later test steps:

| Test period | Labelled illicit caught | Recall | F1 |
|---|---:|---:|---:|
| Steps 35–42 | 778 / 914 | 0.8512 | 0.8876 |
| Steps 43–49 | 3 / 169 | 0.0178 | 0.0243 |

At step 43, the model caught **0 of 24** labelled illicit transactions. The
dataset and this evaluation do not independently establish why the patterns
changed. The practical lesson is that an acceptable overall score does not
guarantee acceptable behavior in a later period. This model should not be used
for unattended decisions.

## 6. What the web service does

FastAPI loads the frozen model and provides four main endpoints:

| Endpoint | Plain-language purpose |
|---|---|
| `GET /health` | Check that the API and model are ready |
| `POST /predict` | Submit transaction features and receive a prediction |
| `POST /feedback` | Report a delayed known label for monitoring |
| `GET /metrics` | Expose counters, timings, and monitoring values to Prometheus |

The replay sends feature values to `/predict` first. Only after getting a
prediction does it send the known label to `/feedback`. Keeping these requests
separate demonstrates delayed feedback: the label is used to measure recent
performance, not as an input to the prediction.

The replay processes labelled test rows in chronological order and writes its
local results to `outputs/replay_predictions.csv`. That output can contain true
labels; those labels are not sent in the prediction request.

## 7. What Prometheus and Grafana show

Prometheus periodically scrapes the API's `/metrics` endpoint. Grafana queries
Prometheus and displays the measurements as time-series panels.

The dashboard includes:

- **Prediction traffic:** successful predictions per second, grouped by the
  model's predicted label.
- **Flagged share:** the share of successful predictions assigned the flagged
  label. This is the model's decision rate, not the true prevalence of illicit
  activity.
- **Latency:** estimated median and high-percentile prediction response times.
- **Drift:** whether recent feature values differ from the training reference.
- **Delayed-label performance:** rolling precision and recall after feedback
  labels arrive.
- **Window sizes and errors:** how much monitoring data has accumulated and how
  often prediction-handler errors occurred.

### Drift is a warning, not an accuracy score

The API calculates Population Stability Index (PSI) for recent inputs compared
with a reference built from training-period data. A high PSI means the observed
feature distribution has shifted. It does **not** show that predictions are
wrong, explain why the shift happened, or prove that the model has lost
accuracy.

The drift panel requires a 500-prediction window before displaying its first
score. The configured high-drift rule checks for PSI above 0.25 for one minute.
The rule entered its firing state during a historical smoke replay; delivery of
external notifications has not been verified.

Rolling precision and recall also need delayed feedback. If no labels have
arrived, the dashboard may show no feedback metrics. A small rolling sample can
be noisy, and labels that arrive selectively may not represent all predictions.

### Optional error reporting

The API can send application errors to Sentry when `SENTRY_DSN` is configured.
Without that setting, the local demo still works and does not need a Sentry
account. A controlled test error was observed during development; it was an
intentional test, not a real production incident.

## 8. Running the demo

The demo requires Docker with Compose, Python 3.11, the Elliptic CSV files, and
the frozen model bundle. The dataset and model bundle are not stored in Git.
Place the dataset CSVs in `elliptic_bitcoin_dataset/` and the model at
`models/xgboost_smote_frozen.joblib`.

From the project root, install the API/replay dependencies and build the drift
reference:

```bash
python -m pip install -r app/requirements-api.txt
python scripts/build_drift_reference.py
```

Start all three local services:

```bash
docker compose -f app/docker-compose.yml up --build -d
```

In a second terminal, replay 500 rows:

```bash
python scripts/replay.py --limit 500 --delay-seconds 0.01
```

Then open [Grafana](http://localhost:3000) and choose **Elliptic monitoring**.
The local demo login defaults to `admin` / `admin`; change it before sharing the
instance. To replay all 16,670 labelled test rows, omit `--limit 500`. Stop the
services with:

```bash
docker compose -f app/docker-compose.yml down
```

The full replay can take longer. A 500-row replay is usually enough to show
prediction traffic and fill the drift window. The run depends on the saved
model artifact being present; the Compose build cannot create that artifact by
itself.

## 9. Where to find the code

| Area | Main location | What it contains |
|---|---|---|
| API and prediction | `app/` | FastAPI routes, request validation, model loading, and Compose setup |
| Data loading and time split | `src/data/`, `src/features/` | CSV loading, feature preparation, and chronological split rules |
| Models | `src/models/`, `src/graph/` | Tabular estimators, frozen-model utilities, graph construction, and GCN |
| Evaluation | `src/evaluation/` | Classification metrics, threshold selection, and time-period summaries |
| Monitoring | `src/monitoring/`, `app/grafana/`, `configs/prometheus.yml` | Drift/feedback logic, scrape configuration, dashboard, and alert |
| Replay | `scripts/replay.py` | Chronological historical requests and delayed feedback |
| Tests | `tests/` | Checks for API behavior, replay, metrics, models, and monitoring |
| Experiments | `notebooks/` | Exploratory analysis, model comparisons, and monitoring experiments |

The notebooks document experiments. The reusable code is in `src/` and the API
is in `app/`; running a training notebook may train models again.

The automated checks can be run from the project root:

```bash
python -m pytest -q
```

They exercise components such as splitting, model helpers, API requests,
replay, and monitoring. Most tests use small synthetic examples; they do not
retrain the full project or prove performance on new real-world data.

## 10. Questions people often ask

### Does this connect to Bitcoin?

No. It uses static historical data from the Elliptic dataset and replays old
rows through a local API. It does not monitor current blocks or mempool activity.

### Does a flagged transaction mean it is criminal?

No. It is only a model output based on anonymized historical features. It is
not proof of intent, identity, or crime, and it should not be used as the sole
basis for a decision.

### Why report precision and recall?

The known labels are imbalanced. A model could appear accurate by predicting
the more common class most of the time while missing many labelled illicit
transactions. Precision describes the reliability of flags among known labels;
recall describes how many known illicit examples were caught.

### Why was SMOTE used?

It increases minority-class representation during training. It can help a model
learn from fewer minority examples, but it creates synthetic rows and can
introduce unrealistic patterns. It was restricted to training data.

### Does a high drift score mean the model is inaccurate?

No. It means recent inputs differ from the chosen training reference. It is a
reason to investigate, not a direct measure of prediction quality.

### Why did the graph model score lower?

The experiment does not isolate a definitive cause. The graph is sparse, the
tree model already uses neighborhood-derived features, and only one GCN
configuration was evaluated. These are possible factors, not proven
explanations.

### Is the model ready for production?

No. The demo uses historical data, the model's recall collapses in the later
test period, and there is no live feature pipeline or human-review workflow.
Independent evaluation and substantial operational safeguards would be needed
before any real-world use.

## 11. How to explain the demo to an audience

1. Start with the purpose: help prioritize review, not declare guilt.
2. Explain the data and why time order matters.
3. Describe the prediction API and show one replay request stream.
4. Show Grafana and distinguish prediction rate, delayed-label quality, and
   drift.
5. Finish with the most important limitation: performance changes over time,
   and the later-period result is poor.

Avoid presenting the replay as live activity, the drift score as accuracy, or
the overall test score without also explaining the late-period decline.
