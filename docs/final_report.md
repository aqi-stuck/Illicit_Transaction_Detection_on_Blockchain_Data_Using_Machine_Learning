# Illicit Transaction Detection on Blockchain Data Using Machine Learning

**Project report**  
Student, course, instructor, institution and submission date: *to be completed by the student*.

## Abstract

This project investigates whether machine-learning models can identify labelled illicit Bitcoin transactions in the Elliptic dataset. It compares tabular classifiers and a graph convolutional network (GCN), taking account of class imbalance and the order of transactions in time. The validation-selected model is XGBoost trained with SMOTE applied only to the training split. At a validation-selected threshold of 0.55, its recorded test precision, recall, F1 and average precision are 0.8517, 0.7211, 0.7810 and 0.7999, respectively. These overall figures hide a severe decline: recall falls from 0.8512 in test steps 35–42 to 0.0178 in steps 43–49. An inference API and monitoring configuration were built; Prometheus and Grafana runtime health and the configured high-drift rule were verified with a 500-request historical smoke replay, and controlled Sentry and Grafana screenshots were saved. The local project checklist marks the full replay and backup recording complete; those artifacts are not present in this checkout for independent inspection. The system is a research prototype and **does not consume a live blockchain feed**.

## 1. Introduction and objective

Bitcoin transactions form a network of value flows. Investigators may want to prioritize suspicious activity for review, but manually examining every transaction is impractical. A classifier can assign a risk score from available transaction features; it cannot establish criminal intent or replace investigation.

The objectives were to:

1. Explore the Elliptic dataset and its class imbalance.
2. Compare classifiers using later time periods for validation and testing.
3. Address imbalance without leaking validation or test labels into training.
4. Compare graph and tabular methods and explain a selected tree model.
5. Package the selected model in an API and demonstrate monitoring using historical replay.

### Relationship to Weber et al. (2019) and project contribution

This project builds on the Elliptic dataset and problem introduced by Weber et al.; it is not a reproduction of their paper. Both studies use time-ordered transaction data, compare tabular and graph approaches, and discuss the step-43 dark-market shutdown. The experimental protocols and system scope differ:

| Aspect | Weber et al. (2019) | This project |
|---|---|---|
| Methods | Logistic Regression, Random Forest, MLP, GCN/Skip-GCN, EvolveGCN | Logistic Regression, Random Forest, XGBoost, LightGBM, MLP, GCN |
| Split | 70:30 temporal: train steps 1-34; test 35-49 | Train 1-31; validation 32-34; test 35-49 |
| Features/imbalance | Paper describes 166 features; GCN uses weighted cross-entropy | 165 predictor columns; compare no treatment, class weights, and training-only SMOTE |
| Paper/project result | RF was strongest under the paper's protocol (illicit F1 0.788) | Validation-selected XGBoost + SMOTE: test precision 0.8517, recall 0.7211, F1 0.7810, AP 0.7999 at validation-selected threshold 0.55 |
| Scope | Research experiments and Chronograph graph-visualization prototype | FastAPI inference/feedback, Prometheus/Grafana monitoring, PSI drift signal, SHAP, controlled Sentry test, and historical replay |

The paper explicitly identifies a sudden dark-market shutdown at step 43 and reports poor performance after it. This project does **not** claim the event as a new discovery. Its additional finding is model-specific and quantitative: at the frozen threshold, the selected model catches 0 of 24 labelled illicit rows at step 43 and has recall 0.0178 over steps 43-49, compared with 0.8512 in steps 35-42. This demonstrates how the project's respectable aggregate recall of 0.7211 masks a severe late-window failure. The associated FastAPI and monitoring prototype makes that failure inspectable through replay and metrics; PSI is a drift warning, not an accuracy measure.

One project comparison row does have a numerically higher test F1: unweighted XGBoost scored 0.8066 versus the paper's reported Random Forest F1 of 0.788. However, this was not our validation-selected model; selected XGBoost + SMOTE scored F1 0.781. This is not a head-to-head comparison: model sets, feature inputs, splits, and selection procedures differ. The paper's event attribution is external context; this project measures the aligned model failure but does not have independent event metadata to establish the shutdown mechanism. Later GCN analysis also reused the project's test period and is not fully blind. Source: Weber et al., *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics* (2019), https://arxiv.org/abs/1908.02591.

## 2. Data and exploration

The Elliptic dataset contains 203,769 transaction nodes, 234,355 directed edges and 49 discrete time steps. Each node has 165 anonymised features: 94 local features and 71 aggregated neighbourhood features. The graph experiment stores each raw edge in both directions, resulting in 468,710 graph edges. An edge represents a transaction flow; a node is a transaction, not a person.

| Dataset population | Count | Share |
|---|---:|---:|
| Labelled licit | 42,019 | 90.24% of labelled |
| Labelled illicit | 4,545 | 9.76% of labelled |
| Unknown | 157,205 | 77.15% of all nodes |
| All nodes | 203,769 | 100% |

Source labels are `1 = illicit`, `2 = licit` and `unknown = unlabelled`; the project maps them to 1, 0 and -1 respectively. Unknown nodes are excluded from supervised loss and classification metrics, but can provide graph context. Reported rates therefore describe the **labelled subset**, not the prevalence of illicit activity across the whole network. No missing feature values were found among labelled transactions. The data and labels may not represent present-day transactions or all illicit behaviour.

Class proportions vary over time. The EDA notes an average per-step labelled illicit rate of 13.37% in steps 1–34 versus 6.77% in steps 35–49; these are averages of step rates, not pooled proportions. The pooled test prevalence is 6.50%. Exploratory full-dataset correlations and visualisations are descriptive only and were not used for test-informed feature selection. Source: `notebooks/week2_eda/EDA_FINDINGS.md`.

## 3. Methodology

### 3.1 Chronological split and leakage controls

| Split | Time steps | Labelled rows | Illicit rows |
|---|---:|---:|---:|
| Training | 1–31 | 27,615 | 3,060 |
| Validation | 32–34 | 2,279 | 402 |
| Test | 35–49 | 16,670 | 1,083 |

The split simulates training on earlier observations and testing on later ones. Model fitting, standardisation, resampling, early stopping, hyperparameter selection and threshold selection were restricted to training and validation as appropriate. Scaling for logistic regression, MLP and GCN was fitted on training data; tree models used raw features. SMOTE was fitted on training rows only. The test period was first evaluated in Week 5. Later GCN comparison and analysis reused that period after tree results were known, so **later comparisons are not fully blind**. Selection and repeated analysis on one validation window can also overfit it.

#### Validation metrics and selection rules

Average precision for the illicit class (`pr_auc_illicit`, i.e. PR-AUC/AP) was the main ranking criterion because labels are imbalanced. Precision, recall, F1 and ROC-AUC were also reported, but they were not all used to select model configurations. A single chronological validation holdout (steps 32–34) was used; there was no random k-fold cross-validation.

| Model/experiment | What validation decided | Procedure | Where implemented |
|---|---|---|---|
| Logistic regression and random forest baselines | No hyperparameters or threshold were selected. Validation metrics at threshold 0.50 are baseline comparisons. | Fixed configurations (logistic `C=1`, `lbfgs`, max 1,000 iterations; RF 200 trees); no grid search. | `notebooks/week3_baselines/05_logistic_rf.ipynb`; `src/models/baselines.py` |
| Week 4 XGBoost and LightGBM | Early-stopping iteration; validation PR-AUC comparison. | One fixed configuration per estimator (XGBoost: depth 6, learning rate 0.1; LightGBM: 31 leaves, learning rate 0.1), up to 500 rounds; stop after 30 rounds without PR-AUC improvement. The feature ablation also compared 94 local features with all 165 features by validation PR-AUC; it was not a hyperparameter search. | `notebooks/week4_boosting/06_xgboost_lgbm.ipynb`; `src/models/boosting.py` |
| Week 5 XGBoost imbalance treatments | Which of no treatment, class weighting or SMOTE to carry forward. | Same XGBoost settings for all three treatments (500 maximum rounds, depth 6, learning rate 0.1, subsampling 0.8); choose the treatment with the highest validation PR-AUC. | `notebooks/week5_imbalance_mlp/07_imbalance_mlp_tuning.ipynb`; `src/features/imbalance.py`; `src/models/boosting.py` |
| Tuned XGBoost + SMOTE | `max_depth` and `learning_rate`; then the operating threshold. | A custom exhaustive Cartesian grid of 3 depths × 2 learning rates (6 fits), not `GridSearchCV` and not cross-validation. Other settings were fixed (500 maximum rounds, row/column subsampling 0.8, `scale_pos_weight=1`). Each fit used validation PR-AUC for early stopping (patience 30) and candidates were ranked by validation PR-AUC. | `notebooks/week5_imbalance_mlp/07_imbalance_mlp_tuning.ipynb`; `src/models/tuning.py`; `src/models/boosting.py` |
| MLP | Best training epoch; then the operating threshold. | One pre-specified configuration (64/32 hidden units, dropout 0.2, Adam learning rate 0.001, weight decay 0.0001, batch size 256); keep the epoch with best validation PR-AUC (0.9499 at epoch 13), stopping after 8 epochs without improvement (maximum 60). No hyperparameter grid was run. | `notebooks/week5_imbalance_mlp/07_imbalance_mlp_tuning.ipynb`; `src/models/mlp.py`; `src/evaluation/threshold.py` |
| GCN | Best training epoch; then the operating threshold. | One pre-specified configuration (64 hidden channels, dropout 0.5, learning rate 0.01, weight decay 0.0005, illicit-class weight 8.025); keep the epoch with best validation PR-AUC (0.8153 at epoch 34), stopping after 20 epochs without improvement (maximum 150). Each validation step was scored on its own step-capped graph snapshot. No hyperparameter grid was run. | `notebooks/week6_gcn_explainability/08_gcn_shap.ipynb`; `src/models/gcn.py`; `src/evaluation/threshold.py` |

For the Week 5 imbalance models, MLP and GCN, the decision threshold was selected separately from model/configuration selection by maximizing validation F1 over cutoffs 0.05–0.95 in increments of 0.05. This produced thresholds 0.35 (no treatment), 0.75 (class weighting), 0.40 (SMOTE), 0.55 (selected tuned XGBoost), 0.45 (MLP) and 0.90 (GCN). The baseline and Week 4 comparison tables use the default 0.50 cutoff. Precision, recall, F1 and ROC-AUC are reported as supporting metrics; except for threshold selection by F1, they are not separate tuning objectives. Once selected, thresholds were frozen for test evaluation. Reusing one validation window for both tuning and threshold choice can overfit that window; an independent later validation period would be stronger evidence.

### 3.2 Models and imbalance

The experiments included logistic regression, random forest, XGBoost, LightGBM, a two-hidden-layer MLP and a two-layer GCN. XGBoost builds an ensemble of trees sequentially; LightGBM is another boosted-tree implementation. The GCN combines node features with graph-neighbour information. Its training and validation snapshots contain nodes only through their respective cutoffs, while test evaluation uses a graph snapshot through each test step. All nodes within a step are available together, so this is not transaction-by-transaction live inference.

The XGBoost imbalance experiment compared no treatment, class weighting and SMOTE. SMOTE synthesises minority training examples by interpolating between minority neighbours; it does not add new labelled real transactions. The recorded run changed the training set from 27,615 rows with 11.08% illicit to 49,110 rows with 50% synthetic-and-original minority examples. Synthetic examples may not faithfully represent real transactions.

| XGBoost treatment | Validation average precision | Validation F1 at 0.5 | Validation-tuned threshold |
|---|---:|---:|---:|
| No treatment | 0.9965 | 0.9708 | 0.35 |
| Class weighting | 0.9968 | 0.9765 | 0.75 |
| SMOTE | 0.9971 | 0.9774 | 0.40 |
| SMOTE + tuned hyperparameters | 0.9972 | 0.9777 | 0.55 |

The tuned model differs in hyperparameters from the first three, so it is not a pure treatment-only comparison. It was selected using validation average precision, not the later test leaderboard. The selected settings were `max_depth=8`, `learning_rate=0.05` and `best_iteration=155` (zero-based). The decision threshold 0.55 was selected on validation for F1. A higher threshold generally reduces flags and may trade recall for precision, but the exact trade-off depends on the data.

The saved API bundle contains the fitted estimator, feature order and threshold; `scaler=None` is intentional for raw tree features. The original Week 5 in-memory estimator was not archived, so identity with it cannot be established retrospectively. However, the persisted API bundle was evaluated once on all 16,670 labelled test rows and reproduced the recorded Week 5 metrics at the precision shown below. These reproduced scores are the reference for the deployed bundle. The Week 5 notebook now saves its fitted estimator before test evaluation, and notebook 12 loads that artifact instead of fitting a second model.

### 3.3 Evaluation measures

For illicit as the positive class, TP means an illicit transaction flagged illicit, FP a licit transaction flagged illicit, and FN an illicit transaction missed:

- **Precision** = TP / (TP + FP): how many flagged transactions were labelled illicit.
- **Recall** = TP / (TP + FN): how many labelled illicit transactions were found.
- **F1** = 2 × precision × recall / (precision + recall).
- **Average precision (AP)** summarises the precision–recall curve across thresholds; project tables call it `pr_auc_illicit`. It is the scikit-learn average precision, not necessarily trapezoidal PR area.
- **ROC-AUC** measures ranking across true-positive and false-positive rates.

Accuracy alone is misleading for an imbalanced dataset: predicting every labelled transaction as licit would miss every illicit one. AP and ROC-AUC use scores across thresholds; precision, recall and F1 depend on the chosen threshold. Risk scores should not be assumed to be perfectly calibrated probabilities, especially after resampling and distribution shift.

## 4. Results

### 4.1 Validation model comparison

The earlier baseline experiments at threshold 0.5 gave:

| Model / feature set | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| Logistic regression, all | 0.6158 | 0.9129 | 0.7355 | 0.7896 |
| Random forest, all | 0.9897 | 0.9552 | 0.9722 | 0.9934 |
| XGBoost, local only | 0.9795 | 0.9527 | 0.9660 | 0.9957 |
| XGBoost, local + aggregated | 0.9922 | 0.9502 | 0.9708 | 0.9965 |
| LightGBM, all | 0.9872 | 0.9577 | 0.9722 | 0.9956 |
| MLP, all | 0.9219 | 0.8806 | 0.9008 | 0.9499 |

For the specific Week 4 setup, the additional aggregated features improved validation average precision by approximately 0.0008; this is a small observed difference, not a general causal finding. The very high validation scores must not be substituted for later test performance.

### 4.2 Test comparison at frozen thresholds

| Model | Threshold | Precision | Recall | F1 | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost, no treatment | 0.35 | 0.9076 | 0.7258 | 0.8066 | 0.7924 | 0.9273 |
| XGBoost, class weights | 0.75 | 0.9086 | 0.7248 | 0.8064 | 0.7898 | 0.9189 |
| XGBoost, SMOTE | 0.40 | 0.8936 | 0.7211 | 0.7982 | 0.8003 | 0.9355 |
| **Selected XGBoost, SMOTE + tuning** | **0.55** | **0.8517** | **0.7211** | **0.7810** | **0.7999** | **0.9406** |
| MLP | 0.45 | 0.6010 | 0.4367 | 0.5059 | 0.5181 | 0.8822 |
| GCN | 0.90 | 0.4249 | 0.2770 | 0.3354 | 0.3330 | 0.8479 |

The test F1 for unweighted XGBoost is higher than the selected model's; this does not justify retrospectively calling it the validation-selected winner. The GCN validation and threshold were selected using separate snapshots through each validation step (32–34), and its test scores use equivalent per-step snapshots. Nodes within a step are still evaluated as a batch. The GCN also differs from the tree in architecture, preprocessing and imbalance handling, so this comparison does not isolate why it performed worse. The tree test results were known before GCN development; the comparison is not fully blind.

For the selected Week 5 model, the test confusion matrix is:

| Actual / predicted | Licit | Illicit |
|---|---:|---:|
| Licit | 15,451 | 136 |
| Illicit | 302 | 781 |

Thus 302 of 1,083 labelled illicit transactions were missed, and 136 licit transactions were flagged. This is a substantial operational limitation.

![Recorded test confusion matrix](images/test_confusion_primary.png)

![Recorded test precision–recall curve](images/test_precision_recall_primary.png)

### 4.3 Change over test time

At the fixed 0.55 threshold, pooled counts show:

| Window | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Steps 35–42 | 778 | 61 | 136 | 0.9273 | 0.8512 | 0.8876 |
| Steps 43–49 | 3 | 75 | 166 | 0.0385 | 0.0178 | 0.0243 |

At step 43 the model caught 0 of 24 labelled illicit transactions. At step 48 no transactions were flagged, so precision is undefined rather than zero. Weber et al. (2019, Section 4 and Figure 2) identify a sudden dark-market shutdown at step 43 and report that methods perform poorly afterward. Our model-specific collapse aligns with that reported event; the project measures the failure but has no independent event annotation to establish the mechanism itself. Low per-step illicit support makes some individual estimates unstable. Window scores pool counts rather than average step metrics.

![Per-step precision, recall and F1 with illicit support](images/tree_per_step_performance.png)

### 4.4 Explainability

Tree SHAP was applied to 256 validation rows using the reconstructed tree and a tree path-dependent baseline. On that sample, the leading mean absolute contributions were `feat_53` (1.0508), `feat_5` (0.6152), `feat_46` (0.3533), `feat_16` (0.3527) and `feat_55` (0.2957). Contributions are on the model's margin/log-odds scale: positive values raise the model output relative to its baseline and negative values lower it. The feature names are anonymised, correlated features can share attribution, and these scores do not show causation or apply automatically to all future data.

![Mean absolute SHAP contributions on the validation sample](images/shap_feature_importance.png)

## 5. Prototype and monitoring

The frozen inference bundle is loaded by a FastAPI service. `POST /predict` validates and scores the 165 features, `GET /health` reports readiness and `GET /metrics` exposes Prometheus metrics. `POST /feedback` accepts a subsequent true label and predicted label to update a rolling monitoring window; feedback does not retrain the model. The API container, Prometheus and Grafana are defined in Compose.

Prometheus metrics include prediction counts, latency, risk-score distribution, prediction errors and rolling precision/recall. The feature-drift gauge is the maximum per-feature population stability index (PSI) against a training-period reference. Its 500-request window must fill before the configured alert query considers the score. PSI above 0.25 is a heuristic threshold for investigation, not proof of incorrect predictions. The initially pinned Prometheus 2.55.1 image had a zero-byte `/bin/prometheus` and failed with `exec format error`; the Compose pin was updated to Prometheus 3.13.7. Its config validates, the server is healthy, and its API scrape target reports `up`. Following a 500-request historical smoke replay, Grafana's provisioned high-drift rule entered the firing state at PSI 27.63. This exercises the rule with shifted historical data; it is not proof of a live production alert or notification delivery.

The replay sends labelled historical test rows to the API in chronological order, with features only in prediction requests and labels sent afterwards as simulated feedback. Two five-transaction WSL smoke runs and a 500-transaction monitoring smoke replay succeeded. The latter populated prediction, drift and delayed-feedback metrics. This is **simulated historical streaming**, not live blockchain ingestion. The local project checklist marks the full replay and backup recording complete, although those artifacts are not present in this checkout. In-process notebooks also verified metrics and feedback calculations.

Sentry was configured with FastAPI/Starlette integration and optional DSN; a deliberate temporary API error reached Sentry and was resolved. The screenshot below is that controlled event, not a discovered production bug. Ordinary validation errors and exceptions caught and converted into HTTP responses are not automatically guaranteed to appear as Sentry issues. In addition to confirming the project's provisioned dashboard and Prometheus datasource through Grafana's API, the user's Windows Grafana dashboard was aligned with the project's `illicit_*` metrics and its existing Prometheus source at `localhost:9090`. The screenshots show 506 historical replay predictions, a 3.75% model-flagged share, PSI 27.6, and rolling recall 94.1%. These are snapshots of historical replay monitoring, not a live blockchain feed. Curated copies are included under `docs/images/`; generated originals remain in the locally ignored `outputs/` directory.

![Grafana dashboard overview during historical replay](images/Grafana_dashboard.png)

![Grafana drift and delayed-label quality panels during replay](images/Grafana_drift_quality.png)

![Resolved Sentry issue from a controlled test error](images/Sentry_error.png)

## 6. Limitations and future work

- **Temporal failure:** the late-window recall collapse makes the current model unsuitable for unattended real-world use.
- **Label bias:** most nodes are unlabelled; known labels may not represent the wider population.
- **Single dataset and time split:** results are not evidence of generalisation to current Bitcoin activity or other blockchains.
- **Evaluation reuse:** the original tree test was inspected before later GCN comparison; future independent data is needed for a genuinely blind assessment.
- **Model provenance:** the historical Week 5 in-memory estimator was not archived, so its identity with the current bundle cannot be proven. The current bundle's test metrics were directly reproduced once; future Week 5 fits are now saved before held-out evaluation.
- **Graph assumptions:** graph evaluation uses within-step batch snapshots and cannot be claimed as transaction-level real-time inference.
- **Explanation:** SHAP is model-specific, feature identifiers are anonymised, and correlations are not causal explanations.
- **Deployment:** no live transaction source, compatible online feature engineering, ground-truth feedback service, production security or production deployment is implemented.
- **Monitoring:** PSI measures input-distribution shift, not accuracy or its cause; small feedback windows and delayed, selective labels can bias precision and recall. The high-drift rule fired during the historical smoke replay, but notification delivery remains unverified. The local checklist marks the full replay and recording complete; their artifacts are unavailable in this checkout.

Future work should first validate on independent later data, investigate the post-step-42 collapse, assess calibration and decision costs, and test robustness. A real-time deployment would additionally need a lawful transaction source, feature computation compatible with the model, leakage-safe temporal graph construction, delayed-label governance, secure infrastructure and human review.

## 7. Conclusion

The project demonstrates a temporal modelling and monitored-inference workflow, not a production AML system or a reproduction of Weber et al. The paper already identifies the step-43 dark-market shutdown; this project adds a separate three-way evaluation, comparison of boosted trees and imbalance treatments, a quantified failure for its selected model (recall 0.8512 to 0.0178 across the event boundary), and a FastAPI/Prometheus/Grafana replay prototype. Its most important project-specific lesson is that aggregate test recall can conceal a near-total later-window failure. Results are not directly comparable with the paper because protocols differ.

## 8. Figures, evidence and sources

Curated figures used by this report are committed under `docs/images/`. Other generated figures in `figures/` and `outputs/` remain Git-ignored and must be retained or regenerated locally:

1. Class balance and temporal illicit rate: `figures/week2/01_overall_class_balance.png`, `figures/week2/03_illicit_rate_over_time.png`.
2. Test confusion matrix and PR curve: `figures/week5/test_confusion_primary.png`, `figures/week5/test_precision_recall_primary.png`.
3. SHAP importance and beeswarm: `figures/week6/shap_feature_importance.png`, `figures/week6/shap_beeswarm.png`.
4. Test performance by time step: `figures/week6/tree_per_step_performance.png`.
5. Monitoring screenshots: `outputs/Sentry_error.png`, `outputs/Grafana_dashboard.png`, and `outputs/Grafana_drift_quality.png`.
6. Model evidence screenshots: `outputs/Model_test_confusion_matrix.png`, `outputs/Model_precision_recall_curve.png`, `outputs/Model_temporal_performance.png`, `outputs/Model_initial_SMOTE_threshold_sweep.png`, `outputs/Model_gcn_training_curve.png`, and `outputs/Model_shap_feature_importance.png`. These are local copies of the plots in `figures/`.

Source artifacts include the executed Week 3–6 notebooks, `figures/week5/test_metrics.csv`, `figures/week6/gcn_tree_test_comparison.csv`, `figures/week6/tree_temporal_window_summary.csv`, `figures/week6/shap_validation_importance.csv`, and Week 8 monitoring notebooks. Some analysis notebooks and source files are currently untracked; keep them with the project to reproduce these results.

Reference: Weber et al. (2019), *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*, https://arxiv.org/abs/1908.02591. Dataset: Elliptic Data Set, distributed through Kaggle.
