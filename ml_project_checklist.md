# Illicit Transaction Detection on Blockchain Data: 8-Week Checklist

## Before Week 1: Proposal and Lab Presentation

- [x] Fill in the Course and Instructor placeholders on the cover page
- [x] Submit the proposal on Microsoft Teams
- [x] Prepare the short lab presentation (problem, dataset, algorithms, feasibility)
- [x] Practice explaining what a GCN is and what the Elliptic dataset contains

## Week 1: Setup and Data

- [x] Create the GitHub repo with folders: data, notebooks, src, tests, app
- [x] Set up a Python environment (pandas, scikit-learn, XGBoost, LightGBM, imbalanced-learn, PyTorch, PyTorch Geometric, SHAP) → `requirements.txt` (Python 3.11, CPU PyTorch)
- [x] Download the Elliptic dataset (features, edges, classes) from Kaggle
- [x] Join features with labels and check shapes and missing values → `notebooks/week1_setup/01_join_features_labels.ipynb`
- [x] Separate labeled (licit/illicit) nodes from unknown nodes → `src/data/load_data.py`, `notebooks/week1_setup/01_join_features_labels.ipynb`
- [x] Read the original Weber et al. (2019) paper

## Week 2: Exploratory Data Analysis

- [x] Plot class balance overall and per time step → `notebooks/week2_eda/02_class_balance_time.ipynb`
- [x] Plot illicit rate over time → `notebooks/week2_eda/02_class_balance_time.ipynb`
- [x] Plot feature distributions and top feature correlations → `notebooks/week2_eda/03_feature_distributions.ipynb`
- [x] Make a UMAP or t-SNE plot colored by licit/illicit → `notebooks/week2_eda/04_umap_graph_viz.ipynb`
- [x] Draw one small transaction neighborhood with NetworkX and PyVis → `notebooks/week2_eda/04_umap_graph_viz.ipynb`
- [x] Define the temporal split: train steps 1-31, validation steps 32-34, test steps 35-49 → `src/features/temporal_split.py`
- [x] Hold out the last few training steps as validation → `src/features/temporal_split.py`
- [x] Write up EDA findings → `notebooks/week2_eda/EDA_FINDINGS.md`

## Week 3: Baseline and Tree Models

- [x] Fit scaling on training data only → `notebooks/week3_baselines/05_logistic_rf.ipynb`
- [x] Train Logistic Regression baseline → `notebooks/week3_baselines/05_logistic_rf.ipynb`, `src/models/baselines.py`
- [x] Train Random Forest → `notebooks/week3_baselines/05_logistic_rf.ipynb`, `src/models/baselines.py`
- [x] Set up MLflow and log every run (parameters and metrics) → `src/utils/mlflow_utils.py`, `configs/mlflow.env`
- [x] Report illicit-class precision, recall, F1, PR-AUC, ROC-AUC → `src/evaluation/metrics.py`
- [x] Plot confusion matrix and precision-recall curve for each model → `src/evaluation/metrics.py`

## Week 4: Boosting Models and Feature Experiments

- [x] Train XGBoost → `notebooks/week4_boosting/06_xgboost_lgbm.ipynb`, `src/models/boosting.py`
- [x] Train LightGBM → `notebooks/week4_boosting/06_xgboost_lgbm.ipynb`, `src/models/boosting.py`
- [x] Run feature experiment: local features only vs. local + aggregated → `src/features/build_features.py`
- [x] Build a comparison table of all models on validation
- [x] Note any signs of overfitting

## Week 5: Imbalance, MLP, and Tuning

- [x] Compare class weights vs. SMOTE (training data only) vs. no treatment → `notebooks/week5_imbalance_mlp/07_imbalance_mlp_tuning.ipynb`
- [x] Tune the decision threshold on the validation set
- [x] Train the MLP in PyTorch → `src/models/mlp.py`
- [x] Tune hyperparameters with time-aware validation (not random k-fold)
- [x] Make one table showing the effect of each imbalance technique
- [x] Evaluate the best models once on the test set (steps 35-49)

## Week 6: GCN and Explainability (Freeze the Model)

- [x] Build the graph in PyTorch Geometric (nodes, edges, features, train mask) → `notebooks/week6_gcn_explainability/08_gcn_shap.ipynb`, `src/models/gcn.py`
- [x] Train the GCN (use free Colab/Kaggle GPU if needed)
- [x] Compare GCN vs. best tree model honestly, and explain the result
- [x] Run SHAP on the best tree model → `src/evaluation/explainability.py`
- [x] Plot per-time-step performance (look at the drop around step 43)
- [x] **Freeze the best model, scaler, and threshold. Save with joblib** → `models/`

## Week 7: Deployment

- [x] Write the FastAPI app with POST /predict, GET /health, GET /metrics → `app/main.py`, `app/predictor.py`
- [x] Validate inputs with Pydantic → `app/schemas.py`
- [x] Add pytest tests (valid input, missing fields, extreme values) → `tests/test_api.py`
- [x] Write the Dockerfile → `app/Dockerfile`
- [x] Write docker-compose.yml (API + Prometheus + Grafana) → `app/docker-compose.yml`
- [x] Set up GitHub Actions: run tests, build image on every push
- [x] Write the replay script that sends test steps 35-49 to the API in time order → `scripts/replay.py`

## Week 8: Monitoring, Report, and Presentation

- [x] Expose Prometheus metrics: total predictions by label, latency histogram, risk score distribution → `notebooks/week8_monitoring/09_monitoring_replay.ipynb`
- [x] Add a drift score (PSI or KS test) as a gauge → `src/monitoring/drift.py`
- [x] Add rolling precision and recall gauges (from replay, using true labels) → `src/monitoring/performance.py`, `POST /feedback`
- [x] Add an error counter → `illicit_prediction_errors_total`, verified in `notebooks/week8_monitoring/12_error_counter.ipynb`
- [x] Build the Grafana dashboard: traffic and latency, flagged-illicit rate, drift, precision/recall → `app/grafana/dashboards/elliptic-monitoring.json` (provisioned and confirmed by Grafana API; the user's Windows Grafana dashboard was also aligned to the project metrics)
- [x] Add a Grafana alert rule for high drift → `app/grafana/provisioning/alerting/high-drift.yml` (runtime rule entered firing state after a 500-request historical smoke replay; notification delivery not verified)
- [x] Connect Sentry (Python SDK with the FastAPI integration) → `app/observability.py` (optional DSN, tracing, and warning/error logs)
- [x] Trigger a deliberate FastAPI error and confirm Sentry catches it → `ILLICIT-TRANSACTION-API-1`
- [x] Run a small API replay with delayed feedback → two 5-transaction WSL runs and one 500-transaction monitoring smoke replay
- [ ] Run the full replay and record a screen capture as a backup
- [x] Write the final report (results tables, curves, SHAP, per-time-step analysis, limitations) → `docs/final_report.md`
- [x] Describe monitoring honestly as simulated streaming with replayed data → `docs/final_report.md`
- [x] Prepare detailed viva study guide → `docs/viva_preparation.md`
- [x] Prepare audience-facing project presentation guide → `explanation.md`
- [x] Take a Sentry screenshot → `outputs/Sentry_error.png` (local, Git-ignored)
- [x] Take Grafana screenshots with data → `outputs/Grafana_dashboard.png`, `outputs/Grafana_drift_quality.png` (local, Git-ignored)
- [x] Save model evaluation/training figures for the demo → `outputs/Model_*.png` (local, Git-ignored; includes test, temporal, SHAP, threshold and GCN-training plots)
- [ ] Build the final presentation and rehearse the live demo

## Live Demo: Copy/Paste Commands

Run these in **WSL** from the project root. Use the WSL virtual environment; plain `python` may not be on the WSL PATH.

```bash
cd "/mnt/d/manjaro_files/projects(progress)/ilicit transaction bitcoin ml/Illicit_Transaction_Detection_on_Blockchain_Data_Using_Machine_Learning"
```

Start the API, Prometheus, and Compose Grafana only if they are not already running:

```bash
docker compose -f app/docker-compose.yml up -d --build
```

Verify readiness and that Prometheus can scrape the API:

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:9090/-/healthy
curl -fsS http://127.0.0.1:9090/api/v1/targets
```

Replay 500 historical test rows gradually so prediction, feedback, and drift metrics move during the demo:

```bash
~/.venvs/elliptic-ml/bin/python scripts/replay.py \
  --limit 500 \
  --delay-seconds 0.2 \
  --output outputs/grafana_live_demo.csv
```

While the replay runs, open the **Windows Grafana** dashboard at:

```text
http://localhost:3000/d/ml-model-monitoring/ml-model-monitoring-illicit-transaction-detector
```

Set **Last 15 minutes** and **5s refresh**. This Windows Grafana uses Prometheus at `http://localhost:9090`; it is separate from the Grafana container in the WSL Compose stack. Prometheus scrapes every 15 seconds. Wait for at least one scrape, and note that the PSI/alert window requires 500 predictions. This is a paced historical smoke replay—not live blockchain traffic or the full replay.

If Compose recreates the API, its in-memory drift and feedback windows restart empty; run the 500-row replay after the API is healthy.

For model training and recorded metrics, open `notebooks/week5_imbalance_mlp/07_imbalance_mlp_tuning.ipynb` and use its saved outputs, then show the model figures in `outputs/`. Do not present `Model_gcn_training_curve.png` as the XGBoost training curve; it belongs to the GCN comparison.

## If You Fall Behind

- [ ] Drop the GCN before cutting any evaluation work
- [ ] Use local Docker Compose for the demo instead of a full cloud deployment
- [x] Skip the Ethereum dataset
