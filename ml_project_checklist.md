# Illicit Transaction Detection on Blockchain Data: 8-Week Checklist

## Before Week 1: Proposal and Lab Presentation

- [ ] Fill in the Course and Instructor placeholders on the cover page
- [ ] Submit the proposal on Microsoft Teams
- [ ] Prepare the short lab presentation (problem, dataset, algorithms, feasibility)
- [ ] Practice explaining what a GCN is and what the Elliptic dataset contains

## Week 1: Setup and Data

- [ ] Create the GitHub repo with folders: data, notebooks, src, tests, app
- [ ] Set up a Python environment (pandas, scikit-learn, XGBoost, LightGBM, imbalanced-learn, PyTorch, PyTorch Geometric, SHAP)
- [ ] Download the Elliptic dataset (features, edges, classes) from Kaggle
- [ ] Join features with labels and check shapes and missing values
- [ ] Separate labeled (licit/illicit) nodes from unknown nodes
- [ ] Read the original Weber et al. (2019) paper

## Week 2: Exploratory Data Analysis

- [ ] Plot class balance overall and per time step
- [ ] Plot illicit rate over time
- [ ] Plot feature distributions and top feature correlations
- [ ] Make a UMAP or t-SNE plot colored by licit/illicit
- [ ] Draw one small transaction neighborhood with NetworkX and PyVis
- [ ] Define the temporal split: train steps 1-34, test steps 35-49
- [ ] Hold out the last few training steps as validation
- [ ] Write up EDA findings

## Week 3: Baseline and Tree Models

- [ ] Fit scaling on training data only
- [ ] Train Logistic Regression baseline
- [ ] Train Random Forest
- [ ] Set up MLflow and log every run (parameters and metrics)
- [ ] Report illicit-class precision, recall, F1, PR-AUC, ROC-AUC
- [ ] Plot confusion matrix and precision-recall curve for each model

## Week 4: Boosting Models and Feature Experiments

- [ ] Train XGBoost
- [ ] Train LightGBM
- [ ] Run feature experiment: local features only vs. local + aggregated
- [ ] Build a comparison table of all models on validation
- [ ] Note any signs of overfitting

## Week 5: Imbalance, MLP, and Tuning

- [ ] Compare class weights vs. SMOTE (training data only) vs. no treatment
- [ ] Tune the decision threshold on the validation set
- [ ] Train the MLP in PyTorch
- [ ] Tune hyperparameters with time-aware validation (not random k-fold)
- [ ] Make one table showing the effect of each imbalance technique
- [ ] Evaluate the best models once on the test set (steps 35-49)

## Week 6: GCN and Explainability (Freeze the Model)

- [ ] Build the graph in PyTorch Geometric (nodes, edges, features, train mask)
- [ ] Train the GCN (use free Colab/Kaggle GPU if needed)
- [ ] Compare GCN vs. best tree model honestly, and explain the result
- [ ] Run SHAP on the best tree model
- [ ] Plot per-time-step performance (look at the drop around step 43)
- [ ] Optional: repeat the best model on the Ethereum Fraud Detection dataset
- [ ] **Freeze the best model, scaler, and threshold. Save with joblib**

## Week 7: Deployment

- [ ] Write the FastAPI app with POST /predict, GET /health, GET /metrics
- [ ] Validate inputs with Pydantic
- [ ] Add pytest tests (valid input, missing fields, extreme values)
- [ ] Write the Dockerfile
- [ ] Write docker-compose.yml (API + Prometheus + Grafana)
- [ ] Set up GitHub Actions: run tests, build image on every push
- [ ] Deploy the API to Render (or similar) and test the public URL
- [ ] Write the replay script that sends test steps 35-49 to the API in time order

## Week 8: Monitoring, Report, and Presentation

- [ ] Expose Prometheus metrics: total predictions by label, latency histogram, risk score distribution
- [ ] Add a drift score (PSI or KS test) as a gauge
- [ ] Add rolling precision and recall gauges (from replay, using true labels)
- [ ] Add an error counter
- [ ] Build the Grafana dashboard: traffic and latency, flagged-illicit rate, drift, precision/recall
- [ ] Add a Grafana alert rule for high drift
- [ ] Connect Sentry (Python SDK with the FastAPI integration)
- [ ] Send a deliberately malformed request and confirm Sentry catches it
- [ ] Run the full replay and record a screen capture as a backup
- [ ] Write the final report (results tables, curves, SHAP, per-time-step analysis, limitations)
- [ ] Describe monitoring honestly as simulated streaming with replayed data
- [ ] Take dashboard and Sentry screenshots
- [ ] Build the final presentation and rehearse the live demo
- [ ] Wake the Render instance before presenting (free instances can sleep)

## If You Fall Behind

- [ ] Drop the GCN before cutting any evaluation work
- [ ] Use local Docker Compose for the demo instead of a full cloud deployment
- [ ] Skip the Ethereum dataset
