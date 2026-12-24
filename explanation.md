# Elliptic Transaction Detection and Monitoring — Project Guide

This is the detailed guide to the project as it exists in the repository. It
describes the dataset, feature handling, experiments, saved model, API, replay
process, monitoring, deployment files, tests, and known limitations. It is
intended as a technical and functional reference.

## 1. Project overview

The project studies whether machine-learning models can help prioritize
historical Bitcoin transactions for human review. It compares models using
transaction-level features and a graph neural network that also uses
transaction relationships. It then packages one selected tree model behind a
FastAPI service and demonstrates service monitoring by replaying historical
transactions.

```text
Elliptic CSV files
  ├── Features, classes, and transaction edges
  └── Chronological train / validation / test periods
           ↓
Model experiments and validation-based selection
           ↓
Frozen XGBoost + SMOTE bundle
           ↓
FastAPI /predict ← historical replay script
           ↓
Prometheus /metrics → Grafana dashboard and drift alert
```

The replay is simulated historical traffic. The project does not ingest new
Bitcoin blocks or mempool activity, identify people, determine criminal intent,
or make investigation decisions.

### Main components

| Component | Responsibility |
|---|---|
| Python analysis code | Load and transform the data, train models, evaluate results, and produce plots |
| Frozen model bundle | Preserve the selected estimator, feature order, threshold, and metadata for inference |
| FastAPI | Validate prediction requests, run the frozen model, accept delayed outcome feedback, and expose metrics |
| Replay script | Send labelled historical test rows to the API in time order |
| Prometheus | Scrape and retain API counters, histograms, and gauges |
| Grafana | Query Prometheus and display prediction, latency, drift, and feedback panels |

## 2. Dataset and input files

The project uses the public [Elliptic Bitcoin dataset on Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).
The dataset is not included in Git because of its size. Extract its CSV files
under `elliptic_bitcoin_dataset/`.

### The three CSV files

| File | Contents | How the project uses it |
|---|---|---|
| `elliptic_txs_features.csv` | One row per transaction; no header; transaction ID, time step, and 165 feature values | Inputs to tabular models, API replay, and drift-reference creation |
| `elliptic_txs_classes.csv` | `txId` and `class` columns | Supplies licit/illicit/unknown labels for supervised experiments and delayed feedback |
| `elliptic_txs_edgelist.csv` | Directed pairs `txId1`, `txId2` | Supplies transaction connections for graph construction and the GCN |

The feature file has 167 columns in total: transaction ID, time step, then
`feat_1` through `feat_165`.

### What a row and label mean

- A **node** is a transaction in this dataset, not a person or wallet owner.
- An **edge** is a recorded flow/connection from one transaction ID to another.
- A **time step** is the dataset's ordered time bucket, numbered 1–49. It is not
  a timestamp that the project can use as a current-time feed.
- Source class `"1"` means illicit, `"2"` means licit, and `"unknown"` means no
  known label.
- Internally, the project maps those values to `1` (illicit), `0` (licit), and
  `-1` (unknown), respectively.

The dataset has 203,769 transaction nodes, 234,355 directed input edges, and
165 anonymized features per transaction. The published label counts used here
are 42,019 licit, 4,545 illicit, and 157,205 unknown. Unknown rows are not
relabelled licit or used as negative examples in supervised metrics.

### Local and neighborhood features

The 165 feature columns have two groups:

- `feat_1`–`feat_94`: 94 local transaction features.
- `feat_95`–`feat_165`: 71 precomputed neighborhood-aggregate features.

The names are anonymized. The code can identify that a column is a feature; it
cannot safely infer that a particular feature represents a real-world activity.
Experiments compare local features with all 165 features. The selected API model
uses all 165, in the exact order saved in its model bundle.

## 3. Time-aware data preparation

Transaction behavior and label proportions change across the dataset's timeline.
A random train/test split could place later examples in the training data and
earlier examples in the test data. This project instead holds out later time
steps:

| Split | Time steps | Labelled rows | Role |
|---|---:|---:|---|
| Training | 1–31 | 27,615 | Fit model parameters and training-only preprocessing |
| Validation | 32–34 | 2,279 | Compare settings, early-stop models, and choose a threshold |
| Test | 35–49 | 16,670 | Evaluate the frozen choices on a later period |

The 16,670 labelled test rows contain 1,083 labelled illicit rows. The remaining
test-period transactions with unknown labels are not part of the supervised
precision/recall calculations.

### Leakage safeguards

- Train, validation, and test time-step ranges do not overlap.
- Scalers are fitted on training rows only, then reused on validation and test.
- SMOTE only sees training rows.
- XGBoost tuning and early stopping use validation rows, not test rows.
- The decision threshold is selected on validation and then frozen for test
  evaluation.
- The GCN uses a separate graph snapshot capped at each target time step.
  Merely masking future labels would not be sufficient: future node features
  could otherwise influence earlier predictions through graph message passing.

There is an important experiment-history caveat: the initial tree test results
were known before later GCN and temporal analyses. Those later analyses reuse
the test period, so those comparisons are not completely blind.

## 4. Feature and class-imbalance handling

### Feature scaling

Tree models such as XGBoost and random forest use the raw feature values; their
splits are based on feature thresholds. Logistic regression, the MLP, and the
GCN use scaled values. When scaling is needed, the scaler is fitted on the
training subset only. The graph builder retains the fitted scaler with the graph
object so it can be applied consistently.

The frozen XGBoost API model explicitly stores `scaler=None`; this makes clear
that no scaling step is expected at inference time.

### Class imbalance

Only about 9.8% of rows with known labels are illicit. The project compares
three ways to handle the smaller positive class:

1. **No treatment:** use the observed training frequencies.
2. **Class weighting:** give errors on illicit training rows more weight. The
   weight is the licit-to-illicit training count ratio (about 8.025 for the
   training split).
3. **SMOTE:** synthesize minority training rows by interpolating between
   existing minority examples. These synthetic rows are not genuine
   transactions.

SMOTE changes the labelled training set from 27,615 rows to 49,110 rows, with
the resampled classes balanced. Validation and test data are never resampled.
Resampling before the chronological split could leak information from later
periods into training.

## 5. Models and model selection

### Models included in the experiments

- **Logistic regression:** a linear baseline fitted on scaled features.
- **Random forest:** an ensemble of decision trees fitted on raw features.
- **XGBoost:** gradient-boosted trees; new trees progressively correct errors
  in the existing ensemble.
- **LightGBM:** another gradient-boosted tree implementation.
- **MLP:** a small feed-forward neural network over scaled feature rows.
- **GCN:** a graph convolutional network that aggregates information from
  connected transactions.

The API does not train a model per request. It loads the saved XGBoost bundle
once and applies that frozen model.

### Selected XGBoost model

The deployed bundle contains the validation-selected XGBoost model trained with
SMOTE. The tuning notebook compared a custom six-combination grid:

| Parameter | Values tried |
|---|---|
| `max_depth` | 4, 6, 8 |
| `learning_rate` | 0.05, 0.1 |

Other search settings included a maximum of 500 boosting rounds, row and column
subsampling of 0.8, random seed 42, and early stopping after 30 rounds without
validation PR-AUC improvement. This was not k-fold cross-validation or
`GridSearchCV`; each candidate was trained on steps 1–31 and checked against
steps 32–34.

The selected settings were `max_depth=8` and `learning_rate=0.05`, with best
iteration 155 (zero-based). Validation average precision was 0.9972. After the
configuration was selected, the threshold was swept separately on validation;
0.55 maximized validation F1 for the saved bundle.

Average precision was the main configuration-selection metric because the
positive class is rare. Threshold-dependent precision, recall, and F1 were
still examined, but they answer a different question: how a particular
probability cutoff turns scores into decisions.

### Experiment progression on validation

The earlier baseline and boosting notebooks compared models at a common 0.50
threshold on the same 2,279 labelled validation rows (402 illicit). These are
validation results, not additional test-set results:

| Validation experiment | Precision | Recall | F1 | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression, 165 features | 0.6158 | 0.9129 | 0.7355 | 0.7896 | 0.9567 |
| Random forest, 165 features | 0.9897 | 0.9552 | 0.9722 | 0.9934 | 0.9973 |
| XGBoost, 165 features | 0.9922 | 0.9502 | 0.9708 | 0.9965 | 0.9991 |
| LightGBM, 165 features | 0.9872 | 0.9577 | 0.9722 | 0.9956 | 0.9987 |
| XGBoost, 94 local features | 0.9795 | 0.9527 | 0.9660 | 0.9957 | 0.9989 |

The Week 5 imbalance comparison held the XGBoost recipe constant and changed
the treatment. At threshold 0.50, validation average precision was 0.9965 with
no treatment, 0.9968 with class weighting, and 0.9971 with SMOTE. The six-way
parameter search raised the selected SMOTE candidate's validation average
precision to 0.9972. Its validation F1 was 0.9777 at 0.50 and 0.9789 at the
separately selected 0.55 threshold. This small difference is why the search's
ranking metric (average precision) and the deployed operating threshold (F1
selection) are described separately.

### Neural-network experiment settings

The MLP uses two hidden layers of 64 and 32 units, ReLU activations, 0.2
dropout, and a single output logit. The Week 5 run used Adam with learning rate
`1e-3`, weight decay `1e-4`, batches of 256, at most 60 epochs, patience 8,
seed 42, and an unweighted binary-cross-entropy-with-logits loss. The best
validation PR-AUC checkpoint was epoch 13; early stopping ended training after
21 epochs. Those settings are an experiment, not part of API inference.

### What the GCN does

The project GCN has two graph convolution layers:

```text
165 input features → GCNConv(64) → ReLU → dropout → GCNConv(2 class logits)
```

The convolutions use degree-normalized neighbor aggregation. Two layers allow
information to travel roughly two graph hops. The implementation uses Adam,
validation average precision for epoch selection, and early stopping. The best
validation epoch recorded for the experiment was 34, with validation average
precision 0.8153. The recorded run used dropout 0.5, Adam with learning rate
0.01 and weight decay `5e-4`, a maximum of 150 epochs, patience 20, and a
training-derived illicit-class loss weight of about 8.025.

The source edge list is directed; the graph builder symmetrizes the edges for
message passing. Unknown-label nodes remain in the graph as possible feature
context, but only known-label training nodes contribute to supervised loss.
Validation and prediction are performed on snapshots containing nodes available
through the target time step. All target nodes in one time step are scored
together; this is not per-transaction streaming inference.

### Model-selection and archive caveat

The Week 5 tuning notebook now saves the fitted validation-selected estimator
before test evaluation. The later freeze notebook loads that estimator instead
of fitting another one. A local saved bundle reproduced the recorded Week 5
test metrics at the published precision. However, the original in-memory Week
5 estimator was not archived, so its exact byte-for-byte identity with the
current bundle cannot be established.

## 6. Evaluation results and how to interpret them

The following table reports recorded results on the 16,670 labelled test rows.
Each model uses its own validation-selected threshold.

| Model | Threshold | Precision | Recall | F1 | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, no imbalance treatment | 0.35 | 0.9076 | 0.7258 | 0.8066 | 0.7924 | 0.9273 |
| XGBoost, class weighting | 0.75 | 0.9086 | 0.7248 | 0.8064 | 0.7898 | 0.9189 |
| XGBoost, SMOTE | 0.40 | 0.8936 | 0.7211 | 0.7982 | 0.8003 | 0.9355 |
| **Selected XGBoost, SMOTE + tuning** | **0.55** | **0.8517** | **0.7211** | **0.7810** | **0.7999** | **0.9406** |
| MLP | 0.45 | 0.6010 | 0.4367 | 0.5059 | 0.5181 | 0.8822 |
| GCN | 0.90 | 0.4249 | 0.2770 | 0.3354 | 0.3330 | 0.8479 |

The unweighted XGBoost comparison row has a higher test F1 than the selected
model. That does not make it the selected model: selection used validation
results, not test F1. The chosen bundle optimizes the project's validation
selection procedure. These results are project-specific and should not be
treated as a controlled comparison with another study's results.

### Metric definitions

Treat illicit as the positive class:

- **True positive (TP):** a labelled illicit transaction the model flagged.
- **False positive (FP):** a labelled licit transaction the model flagged.
- **False negative (FN):** a labelled illicit transaction the model did not
  flag.
- **True negative (TN):** a labelled licit transaction the model did not flag.
- **Precision = TP / (TP + FP):** among model flags, the fraction labelled
  illicit.
- **Recall = TP / (TP + FN):** among labelled illicit transactions, the
  fraction flagged.
- **F1:** the harmonic balance of precision and recall.
- **Average precision:** summarizes ranking quality across the
  precision–recall curve. It is not necessarily the trapezoidal area under that
  curve.
- **ROC-AUC:** summarizes positive-vs-negative ranking over false-positive and
  true-positive rates.

Accuracy is not a useful headline on its own here: because licit rows dominate
known labels, a model that always predicts licit could achieve high accuracy
while finding no illicit rows. Average precision and ROC-AUC use probability
scores and do not depend on a single decision threshold. Precision, recall, and
F1 do depend on it.

### Selected model confusion counts

At threshold 0.55, the selected model's recorded test confusion matrix is:

| Actual class | Predicted licit | Predicted illicit |
|---|---:|---:|
| Licit | 15,451 (TN) | 136 (FP) |
| Illicit | 302 (FN) | 781 (TP) |

It flagged 917 transactions in total: 781 were labelled illicit and 136 were
labelled licit. It missed 302 of the 1,083 labelled illicit transactions.
These counts apply only to known labels in this test subset.

### Performance over time

The aggregate test result masks a serious change within the test window:

| Test window | Labelled illicit caught | Recall | F1 |
|---|---:|---:|---:|
| Steps 35–42 | 778 / 914 | 0.8512 | 0.8876 |
| Steps 43–49 | 3 / 169 | 0.0178 | 0.0243 |

At step 43, it caught 0 of 24 labelled illicit transactions. The window metrics
pool confusion counts across all rows in that window; they are not an
unweighted average of individual time-step scores. The project dataset does
not independently explain why this change occurred. The result demonstrates
that a good-looking aggregate score does not ensure stable behavior later in
time. This model should not be used for unattended decisions.

## 7. Model explainability

The project includes Tree SHAP analysis for XGBoost. SHAP values estimate how
features contribute to a particular model output relative to a baseline. They
are not causal explanations and do not assign real-world meaning to anonymized
feature names.

The recorded global feature ranking was computed on a 256-row validation
sample using a separately reconstructed tree from the recorded training
recipe. It is not guaranteed to explain the exact frozen API bundle. The
reported leading features were `feat_53`, `feat_5`, `feat_46`, `feat_16`, and
`feat_55`.

For binary XGBoost, the Tree SHAP explanation is of the raw model margin
(log-odds), not directly of the probability or the thresholded class. Correlated
features can share contributions. A feature ranking does not identify a
person, prove a crime, or show that changing a feature would cause an outcome.

The GCN training curve is a curve for the GCN, not for the selected XGBoost
model.

## 8. Frozen model artifact

`models/xgboost_smote_frozen.joblib` is a Joblib-serialized dictionary
containing:

| Field | Purpose |
|---|---|
| `model` | Fitted XGBoost estimator |
| `scaler` | Preprocessor, `None` for this raw-feature tree model |
| `threshold` | Frozen class-decision threshold, 0.55 |
| `feature_names` | Required feature names and their required order |
| `metadata` | Model and experiment details such as selected parameters and split |

`src/models/freeze.py` validates the bundle shape and ensures model feature
count and names line up. At inference, probabilities are generated for the
illicit class; the API predicts label 1 when probability is greater than or
equal to the stored threshold.

**Security note:** Joblib uses Python pickle mechanisms. Loading an untrusted
`.joblib` file can execute code. Only use a model artifact obtained from a
trusted project source.

The bundle is ignored by Git due to its size. A real local Docker build requires
it to exist before the Dockerfile's `COPY` step; CI uses a separate synthetic
bundle only for packaging/health checks, never for project evaluation.

## 9. FastAPI inference service

The API entry point is `app/main.py`. It loads the frozen model, checks input,
returns one prediction, and exposes operational metrics.

### Prediction request and response

`POST /predict` expects a JSON object shaped like:

```json
{
  "features": {
    "feat_1": 0.0,
    "feat_2": 0.0
  }
}
```

The real request must include **all feature names in the model bundle** (165
for the selected model). The abbreviated example above is illustrative and is
not a complete valid request.

The response contains:

| Field | Meaning |
|---|---|
| `predicted_label` | 0 for the model's licit decision, 1 for flagged |
| `illicit_probability` | Model score for the illicit class, between 0 and 1 |
| `threshold` | Frozen threshold used to produce `predicted_label` |
| `model_name` | Name recorded in bundle metadata, normally `xgboost` |

### Input validation

The Pydantic schema rejects empty feature maps, unexpected top-level fields,
non-finite numbers, and feature values whose absolute magnitude exceeds
`1e12`. The predictor then verifies that the received feature names exactly
match the frozen model's names. Missing or extra names are rejected; feature
order is reconstructed from the bundle, not trusted from the request's JSON
order.

`GET /health` returns whether the model is ready. During application startup,
the API loads the required model bundle and fails to become healthy if that
artifact is unavailable or invalid.

### Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | Readiness response with `status` and `model_loaded` |
| `POST /predict` | Validate and score one feature map |
| `POST /feedback` | Add one delayed `(true_label, predicted_label)` outcome to the rolling monitor |
| `GET /metrics` | Return Prometheus text-format metrics; hidden from the normal OpenAPI operation list |
| `GET /docs` | FastAPI's interactive API documentation |

Feature-schema validation errors are normally returned as HTTP 422. If feature
names reach the predictor but do not match the model, the API also returns 422.
If an inference failure occurs after validation, the API returns HTTP 503 with
a generic model-unavailable message. The error counter tracks errors in the
prediction handler; requests rejected by Pydantic before the handler are not
counted.

The API itself does not use an authentication layer. In the supplied Compose
file, the API port is bound to loopback (`127.0.0.1`) for local use. Do not
expose it directly to an untrusted network.

## 10. Historical replay

`scripts/replay.py` is a client of the running API. It is not an alternate
in-process model evaluation. It:

1. Reads the feature and class CSVs.
2. Selects known-label transactions in test steps 35–49.
3. Sorts the selected rows by time step and transaction ID.
4. Sends only the named feature values to `POST /predict`.
5. Records the prediction, probability, threshold, model name, and observed API
   latency locally.
6. Unless `--no-feedback` is set, reports the true label and predicted label
   to `POST /feedback` after that prediction has completed.
7. Writes the local results CSV.

The true label is never in the `/predict` body. Feedback arrives only after the
prediction, so it cannot change that prediction or retrain the model. It is
used to update recent performance monitoring. The local CSV includes true
labels because it is a research/demo artifact; handle it as labelled data.

### Replay command options

| Option | Default | Meaning |
|---|---|---|
| `--api-url` | `http://127.0.0.1:8000/predict` | Prediction endpoint |
| `--data-dir` | `elliptic_bitcoin_dataset/` | Dataset CSV directory |
| `--output` | `outputs/replay_predictions.csv` | Local results file |
| `--limit` | no limit | Replay the first N chronologically ordered labelled test rows |
| `--delay-seconds` | `0` | Pause between rows to make the simulated stream easier to observe |
| `--timeout` | 10 seconds | Request timeout |
| `--no-feedback` | off | Skip sending delayed labels to `/feedback` |

The default replays all 16,670 labelled test rows. `--limit 500` is a shorter
monitoring smoke run; the script reports progress on the first, last, and every
100th row. A replay with 500 rows is not the full test run.

## 11. Prometheus instrumentation

Prometheus scrapes `GET /metrics`. The supplied configuration uses job name
`illicit-tx-api`, target `api:8000`, and a five-second scrape/evaluation
interval. The API and Prometheus resolve each other on the Compose network.

### API prediction metrics

| Metric | Type | What it records |
|---|---|---|
| `illicit_predictions_total{predicted_label}` | Counter | Completed successful predictions by model decision |
| `illicit_prediction_latency_seconds` | Histogram | Time in the prediction handler; includes requests that fail after reaching that handler |
| `illicit_risk_score` | Histogram | Distribution of returned illicit probabilities |
| `illicit_prediction_errors_total` | Counter | Errors handled inside the prediction endpoint after request validation |

The risk-score histogram uses fixed buckets from 0.01 through 1.0. The
prediction counter increments only after a successful model result. A Pydantic
request rejected before the route runs is not an increment of the prediction
error counter.

### Drift gauges

| Metric | What it represents |
|---|---|
| `illicit_drift_psi` | Highest per-feature PSI in the current request window |
| `illicit_drift_window_size` | Number of requests currently available for the drift calculation |

### Delayed-label gauges

| Metric | What it represents |
|---|---|
| `illicit_rolling_precision` | Precision for illicit predictions in the latest labelled-outcome window |
| `illicit_rolling_recall` | Recall for illicit outcomes in that window |
| `illicit_rolling_window_size` | Number of labelled outcomes in the window |

## 12. Drift monitoring

### Reference creation

Run `scripts/build_drift_reference.py` after placing the feature CSVs in the
expected folder. It reads **all feature rows from training steps 1–31**, not
just rows with known labels, and writes a compact JSON summary to
`configs/drift_reference.json`.

For each feature, the summary stores bin edges and the fraction of training
rows in each bin. Continuous values are represented with quantile bins;
features with only a few distinct values retain bins for those values. Only
the summary is stored by the API; it does not need the raw training rows in
memory.

### Request window and PSI

As predictions arrive, `FeatureDriftMonitor` retains feature values in a
rolling window of 500 requests. It waits until the window fills, then refreshes
the score every 100 new requests. For each feature it compares the reference
bin proportions with proportions in the current window using Population
Stability Index:

```text
PSI = sum((current_share - reference_share)
          * ln(current_share / reference_share))
```

Small epsilon values prevent logarithms of zero. The gauge reports the largest
per-feature PSI, so a shift in one feature is not hidden by averaging it with
many stable features. A two-sample Kolmogorov–Smirnov helper exists for offline
analysis but is not used by the live API monitor.

PSI is a distribution comparison, **not** accuracy, error rate, causal
explanation, or proof that the model is wrong. A high score means the recent
inputs differ from the chosen training reference and warrant investigation.

If the reference JSON is missing or invalid, the API disables drift monitoring
but keeps prediction available. The API code treats drift measurement as
best-effort so a drift exception does not break a valid prediction. The
Dockerfile still expects the reference file to exist during image build because
it copies that file into the image.

## 13. Delayed-label performance monitoring

The replay sends `(true_label, predicted_label)` to `/feedback` after each
prediction. The performance monitor retains up to 500 recent outcomes by
default (`FEEDBACK_WINDOW_SIZE` can change that size). As old outcomes leave
the window, their contribution to true positives, false positives, and false
negatives is subtracted; the new outcome is added.

```text
rolling precision = TP / (TP + FP)
rolling recall    = TP / (TP + FN)
```

If a denominator is zero, the monitor publishes 0.0. Treat that as “no
evidence yet,” not necessarily a measured zero-quality model. The dashboard
filters out the performance lines until the window contains at least one
labelled outcome. Small windows are volatile, and delayed or selective labels
may not represent all predictions.

Feedback updates monitoring gauges only. It never changes the frozen estimator
or any past prediction.

## 14. Grafana dashboard and alert

Grafana's data source is provisioned with UID `elliptic-prometheus` and points
to Prometheus on the Compose network. The dashboard is provisioned in the
**Elliptic monitoring** folder, refreshes every five seconds, and defaults to
the last 15 minutes.

| Dashboard panel | Query concept | Interpretation |
|---|---|---|
| Prediction traffic by decision | 30-second rates of `illicit_predictions_total`, grouped by `predicted_label` | Request volume and model decision distribution |
| Flagged-illicit share | Flagged prediction rate divided by total prediction rate | Share of model decisions; not confirmed illicit prevalence |
| Prediction latency | p50 and p95 estimated from histogram buckets over 30 seconds | Handler response latency; includes attempts that fail after entering the route |
| Worst feature drift | `illicit_drift_psi`, shown only after the 500-request window fills | Largest input-distribution shift, not accuracy |
| Rolling precision and recall | Feedback gauges with a nonempty labelled window | Recent labelled-outcome quality |
| Monitoring window sizes | Drift requests and labelled feedback counts | How much monitoring evidence exists |
| Prediction-pipeline errors | 30-second rate of `illicit_prediction_errors_total` | Errors observed by the API prediction handler |
| Interpretation note | Static dashboard text | Reminds viewers that this is historical replay and labels/metrics need context |

Traffic and latency use 30-second rate windows because the demo scrape interval
is five seconds and the replay is brief. Longer windows can obscure a short
smoke run.

### High-drift alert

`app/grafana/provisioning/alerting/high-drift.yml` evaluates the rule every 20
seconds. It only considers `illicit_drift_psi` after the drift window has at
least 500 requests, and fires when the PSI remains above 0.25 for one minute.
No-data is represented as `NoData`; evaluation errors are represented as
`Error`. The rule entered a firing state during a historical 500-request smoke
replay at PSI 27.63.

An alert rule firing is not the same as delivering an email, page, or other
notification. External notification delivery has not been verified and needs a
Grafana contact point and notification policy.

## 15. Optional Sentry error monitoring

Sentry is optional. With no `SENTRY_DSN`, the API runs locally without sending
events. When configured, the application initializes Sentry's FastAPI,
Starlette, and logging integrations before creating the FastAPI application.
The environment can be set with `SENTRY_ENVIRONMENT` (defaults to `local`), and
`SENTRY_RELEASE` can identify a build.

Trace sampling defaults to 100% in local/development/test environments and 10%
elsewhere; `SENTRY_TRACES_SAMPLE_RATE` overrides it with a value from 0 to 1.
Default PII collection is disabled. A deliberate test error was observed during
development; it was a controlled test and not a production incident.

## 16. Container and local-service layout

### API Docker image

`app/Dockerfile`:

- Starts from Python 3.11 slim.
- Installs the OpenMP runtime required by the CPU XGBoost wheel.
- Installs the smaller API-only pinned dependency set from
  `app/requirements-api.txt`.
- Copies API and reusable source code, the drift reference, and the frozen
  model into the image.
- Runs as a non-root `appuser` with UID 10001.
- Serves Uvicorn on container port 8000 and defines a `/health` container
  health check.

The real model and drift reference must exist before building. CI creates a
temporary synthetic model artifact only to test Docker packaging and health;
it is not the project's evaluation model and must not be used for predictions
or reported results.

### Docker Compose services

`app/docker-compose.yml` defines:

| Service | Purpose | Host port |
|---|---|---:|
| `api` | FastAPI model inference and metrics | `127.0.0.1:8000` |
| `prometheus` | Scrapes the API and stores time series | `127.0.0.1:9090` |
| `grafana` | Visualizes Prometheus data | `127.0.0.1:3000` |

The API is health-checked before Prometheus starts scraping. Grafana uses
provisioned data-source, dashboard, and alert files. Prometheus and Grafana
state use named Docker volumes. `docker compose down` stops/removes the
containers but preserves named volume data; adding `-v` removes those volumes
and their stored data.

The ports are bound to loopback for local use. Grafana's demo username is
`admin`; the default password is `admin`. Set `GRAFANA_ADMIN_PASSWORD` before
sharing the service. This local Compose arrangement is not a production
security configuration.

### Configuration variables

| Variable | Default | Purpose |
|---|---|---|
| `FROZEN_MODEL_PATH` | `models/xgboost_smote_frozen.joblib` in the application | Model bundle location |
| `DRIFT_REFERENCE_PATH` | `configs/drift_reference.json` in the application | Drift baseline location |
| `FEEDBACK_WINDOW_SIZE` | `500` | Number of delayed outcomes retained for performance gauges |
| `SENTRY_DSN` | empty | Enables Sentry when provided |
| `SENTRY_ENVIRONMENT` | `local` | Environment label attached to Sentry events |
| `SENTRY_RELEASE` | empty | Optional Sentry release identifier |
| `SENTRY_TRACES_SAMPLE_RATE` | 1.0 locally, 0.1 otherwise | Fraction of traces sent to Sentry; range 0–1 |
| `GRAFANA_ADMIN_PASSWORD` | `admin` | Local Compose Grafana admin password |

The Compose file passes Sentry variables through to the API. Never commit a
Sentry DSN or other secret.

## 17. Setup and run

### Required artifacts

The repository does not include the Kaggle data or the real model bundle:

1. Download the Elliptic dataset and extract the three CSV files to
   `elliptic_bitcoin_dataset/`.
2. Place the trusted model artifact at
   `models/xgboost_smote_frozen.joblib`.
3. Install Python 3.11 and Docker with Compose.

If the bundle was not supplied with the project files, it can be regenerated
by running the Week 5 tuning notebook in the full environment defined by
`requirements.txt`. That is model training and can take longer than simply
starting the demo. The API-only requirements do not include every notebook
training dependency.

### Prepare and start

From the repository root:

```bash
python -m pip install -r app/requirements-api.txt
python scripts/build_drift_reference.py
docker compose -f app/docker-compose.yml up --build -d
```

The drift-reference step reads the features CSV for training time steps 1–31.
The Docker build requires both the generated JSON reference and the frozen
model bundle.

Check readiness:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:9090/-/healthy
curl -fsS http://127.0.0.1:9090/api/v1/targets
```

Wait for the `illicit-tx-api` Prometheus target to report `up`. Then, in a
second terminal, run a short replay:

```bash
python scripts/replay.py --limit 500 --delay-seconds 0.01
```

Open Grafana at [http://localhost:3000](http://localhost:3000), sign in with
the local demo credentials, and open the **Elliptic monitoring** dashboard.
Use the last-15-minutes time range; it refreshes every five seconds.

To replay every labelled test row instead, omit `--limit`. To keep labels out
of the API entirely, add `--no-feedback`; the true label will still remain in
the local output CSV. Stop the stack with:

```bash
docker compose -f app/docker-compose.yml down
```

The replay output defaults to `outputs/replay_predictions.csv`. It includes
transaction IDs and true labels, so do not share it as if it were unlabeled
prediction data.

## 18. Repository map

| Path | Contents |
|---|---|
| `app/main.py` | FastAPI application, routes, Prometheus instrumentation, and monitoring integration |
| `app/predictor.py` | Frozen-bundle loader and feature-order validation |
| `app/schemas.py` | Typed request and response validation |
| `app/observability.py` | Optional Sentry configuration |
| `app/Dockerfile` | Runtime image build and health check |
| `app/docker-compose.yml` | API, Prometheus, and Grafana local services |
| `app/grafana/dashboards/` | Dashboard JSON |
| `app/grafana/provisioning/` | Prometheus data source, dashboard provider, and alert rule |
| `configs/prometheus.yml` | Scrape target and intervals |
| `configs/systemd/`, `scripts/ensure_demo_network.sh` | Optional host-specific WSL/Docker bridge reconciliation; not needed on a normal single-daemon Docker setup |
| `src/data/` | CSV loading, joining, and label mapping |
| `src/features/` | Feature groups, chronological split, and class-imbalance utilities |
| `src/graph/` | Transaction graph construction and temporal masks |
| `src/models/` | Baselines, boosted trees, tuning, MLP, GCN, and frozen-model utilities |
| `src/evaluation/` | Metrics, threshold tuning, comparison, temporal scoring, and SHAP utilities |
| `src/monitoring/` | PSI drift and delayed-label performance tracking |
| `scripts/replay.py` | API-based chronological historical replay |
| `scripts/build_drift_reference.py` | Training-period reference creation for the drift monitor |
| `notebooks/` | Experiment records and exploratory analysis |
| `tests/` | Unit and integration-style checks |
| `.github/workflows/ci.yml` | Test, image-build, and container-health workflow |

`mlruns/`, `outputs/`, the model bundle, and the dataset are local/generated
artifacts and are not a substitute for checked-in source code.

## 19. Notebook inventory

Notebooks are records of experiments. Shared behavior used by the API and tests
lives in `src/`; executing a training notebook can fit models again.

| Notebook | Purpose |
|---|---|
| `week1_setup/01_join_features_labels.ipynb` | Load and join CSV data; inspect shapes, missing values, and label mapping |
| `week2_eda/02_class_balance_time.ipynb` | Examine label counts and known-class balance over time |
| `week2_eda/03_feature_distributions.ipynb` | Explore anonymized feature distributions and correlations |
| `week2_eda/04_umap_graph_viz.ipynb` | Create a sampled UMAP visualization and small graph view |
| `week3_baselines/05_logistic_rf.ipynb` | Train logistic-regression and random-forest baselines |
| `week4_boosting/06_xgboost_lgbm.ipynb` | Compare boosted-tree models and local vs. neighborhood aggregate features |
| `week5_imbalance_mlp/07_imbalance_mlp_tuning.ipynb` | Compare imbalance treatments, train the MLP, tune XGBoost and threshold, and save the selected estimator |
| `week6_gcn_explainability/08_gcn_shap.ipynb` | Build the transaction graph, train/evaluate the GCN, and record graph-model analysis |
| `week6_gcn_explainability/09_gcn_tree_comparison.ipynb` | Compare GCN and selected tree on validation/test; comparison caveats apply |
| `week6_gcn_explainability/10_tree_shap.ipynb` | Produce Tree SHAP explanations for a reconstructed XGBoost model |
| `week6_gcn_explainability/11_temporal_performance.ipynb` | Summarize and plot the frozen model's per-step test behavior |
| `week6_gcn_explainability/12_freeze_model.ipynb` | Load the Week 5 saved estimator and prepare/reuse its inference bundle |
| `week8_monitoring/09_monitoring_replay.ipynb` | Exercise prediction requests and Prometheus output with a small replay |
| `week8_monitoring/10_drift_monitoring.ipynb` | Build and verify feature PSI monitoring |
| `week8_monitoring/11_precision_recall_monitoring.ipynb` | Verify rolling performance metrics from delayed labels |
| `week8_monitoring/12_error_counter.ipynb` | Check which prediction errors increment the API error counter |
| `week8_monitoring/13_high_drift_alert.ipynb` | Exercise high-drift alert configuration and PSI behavior |
| `week8_monitoring/14_sentry_setup.ipynb` | Check optional Sentry setup without requiring it for offline use |

There is no Week 7 notebook in the current tree; the inference and deployment
code is in `app/`.

## 20. Experiment tracking with MLflow

The experiment notebooks use the helpers in `src/utils/mlflow_utils.py` to
record named runs under the `illicit_transaction_detection` experiment. By
default the tracking store is the local `mlruns/` directory, so a separate
tracking server is not required. `MLFLOW_TRACKING_URI` and
`MLFLOW_EXPERIMENT_NAME` can be configured for another store or experiment.

Runs record relevant parameters (model family, split, feature count, threshold,
imbalance treatment, and model settings), validation metrics, and selected
artifacts such as plots and CSV summaries. The comparison helper reads the
recorded validation metrics back from MLflow rather than maintaining a
separately hand-entered table. MLflow logs experiment history; it does not
serve or automatically retrain the API model.

## 21. Testing and continuous integration

Run the test suite from the repository root:

```bash
python -m pytest -q
```

The tests cover time splitting, features, imbalance handling, models,
evaluation, the API, replay, drift, delayed performance, Grafana configuration,
MLflow helpers, and optional Sentry configuration. Most model tests use small
synthetic arrays to exercise code paths; they do not retrain the full project
or establish performance on new data. `tests/test_load_data.py` is currently a
TODO placeholder and does not yet test data loading.

The GitHub Actions workflow installs the Python 3.11 project environment, runs
the tests, creates a temporary synthetic model bundle for the image build,
builds (but does not publish) the API container, and checks `/health`. The
synthetic bundle exists only in CI. It is not used for evaluation, deployment,
or the historical replay.

## 22. Interpretation, reproducibility, and safety boundaries

- A predicted label is a model decision, not a ground-truth fact.
- The dataset contains unknown labels; “unknown” does not mean “licit.”
- A historical replay demonstrates the service path; it is not real-time
  transaction ingestion.
- A PSI increase detects a feature-distribution change, not a model failure or
  its cause.
- The model's very poor later-period recall rules out unattended operational
  use based on these results.
- The original Week 5 fitted object was not retained, so exact identity of its
  weights and the saved reproduction bundle is unverified even though the
  published test metrics match at displayed precision.
- The GCN and later temporal analyses reused a test period that had already
  been examined for the tree experiments.
- The API has no authentication, authorization workflow, or human-review
  system. Compose binds its ports to localhost for local demonstration only.
- Sentry notification, alert contact points, production deployment, and
  independent external-data evaluation are outside what this demo verifies.

## 23. Glossary

| Term | Meaning in this project |
|---|---|
| **Label** | Known dataset outcome: licit, illicit, or unknown |
| **Positive class** | Illicit (`1`) for the project's binary metrics |
| **Feature** | One numeric model input; names are anonymized |
| **Threshold** | Probability cutoff used to turn an illicit score into label 0 or 1 |
| **SMOTE** | Training-only method that synthesizes minority-class rows |
| **Temporal split** | Train, validate, and test on successive time ranges rather than randomly mixing time |
| **GCN** | Graph convolutional network; combines a node's features with neighbor information |
| **Frozen model** | Saved estimator and inference settings that are loaded without retraining |
| **Delayed feedback** | Reporting a known outcome after prediction for monitoring |
| **PSI** | Population Stability Index; compares feature distributions, not accuracy |
| **Prometheus counter** | Monotonically increasing event count, queried as a rate for dashboard traffic |
| **Histogram** | Bucketed observations used to estimate latency percentiles |
| **Grafana alert rule** | Evaluates a query condition; sending notifications requires separate routing configuration |
