# Random Forest for Anti-Money Laundering Detection

## 1. Objective

Random Forest is implemented to detect suspicious financial
transactions using conventional transaction features and
LLM-generated contextual information.

The objectives are to:

- Develop a baseline Random Forest classifier.
- Optimise model hyperparameters using grouped cross-validation.
- Identify influential predictors.
- Evaluate the additional predictive value of LLM-generated features.

## 2. Dataset and Preprocessing

The model uses the shared preprocessed datasets:

- `data/processed/train.csv`
- `data/processed/test.csv`

| Description | Value |
|---|---:|
| Total transactions | 5,000 |
| Training transactions | 3,964 |
| Testing transactions | 1,036 |
| Training accounts | 649 |
| Testing accounts | 163 |
| Total predictors | 84 |
| Conventional predictors | 60 |
| LLM-derived predictors | 24 |
| Target variable | is_suspicious |
| Random seed | 42 |

The existing account-based train-test split is retained
to prevent account overlap and ensure consistent comparison
across group members' models.

Unscaled datasets are used because Random Forest does not
require feature scaling.

## 3. Model Development

### 3.1 Baseline Random Forest

The baseline uses standard Random Forest hyperparameters
with balanced class weights to address class imbalance.

### 3.2 Hyperparameter Optimisation

RandomizedSearchCV evaluates 20 configurations using
five-fold Stratified Group K-Fold cross-validation.

Average Precision (AP), reported as PR-AUC, is the primary
optimisation metric.

Account identifiers are used exclusively for grouping and
prediction mapping, not as model predictors.

The search completed 100 cross-validation fits in
approximately 0.74 minutes.

### 3.3 Hyperparameter Configuration

| Hyperparameter | Baseline | Optimised |
|---|---|---|
| n_estimators | 100 | 100 |
| max_depth | None | 15 |
| min_samples_split | 2 | 10 |
| min_samples_leaf | 1 | 1 |
| max_features | sqrt | log2 |
| class_weight | balanced | None |
| random_state | 42 | 42 |

## 4. Model Evaluation

PR-AUC is the primary evaluation metric due to the highly
imbalanced distribution of suspicious transactions.

Additional metrics include precision, recall, F1-score,
ROC-AUC and confusion matrix counts.

### 4.1 Cross-Validation Results

| Model | Mean CV PR-AUC | Standard Deviation |
|---|---:|---:|
| Baseline Random Forest | 0.7594 | 0.1610 |
| Optimised Random Forest | 0.8065 | 0.1675 |

### 4.2 Held-Out Testing Results

| Metric | Baseline | Optimised |
|---|---:|---:|
| PR-AUC | 0.9338 | 0.9215 |
| Precision | 0.8780 | 0.8929 |
| Recall | 0.8182 | 0.5682 |
| F1-score | 0.8471 | 0.6944 |
| ROC-AUC | 0.9968 | 0.9955 |
| True negatives | 987 | 989 |
| False positives | 5 | 3 |
| False negatives | 8 | 19 |
| True positives | 36 | 25 |

### 4.3 Final Model Selection

The optimised Random Forest is selected based on its
higher mean training cross-validation PR-AUC.

Although the baseline achieved better held-out testing
performance, the selection criterion prioritises training
cross-validation rather than testing performance.

The selected model detected 25 of 44 suspicious transactions
and generated three false alerts.

Its relatively low recall remains an important limitation.

## 5. Feature Importance Analysis

Mean decrease in impurity (MDI) is used to examine the
relative importance of predictors.

### 5.1 Top Five Predictors

| Predictor | Importance | Source |
|---|---:|---|
| amount_myr | 0.1188 | Conventional |
| kyc_risk_tone | 0.1016 | LLM-derived |
| account_age_days | 0.0832 | Conventional |
| declared_monthly_income | 0.0722 | Conventional |
| customer_segment_unknown | 0.0562 | LLM-derived |

### 5.2 Feature Importance by Source

| Feature Group | Predictors | Total Importance |
|---|---:|---:|
| Conventional | 60 | 73.28% |
| LLM-derived | 24 | 26.72% |

### 5.3 Aggregated LLM Feature Importance

| Original LLM Feature | Importance |
|---|---:|
| KYC risk tone | 10.16% |
| Customer segment | 8.87% |
| Memo category | 4.91% |
| Occupation risk | 1.59% |
| Memo vagueness | 1.19% |

KYC risk tone is the most influential LLM-generated feature
and the second-highest-ranking individual predictor.

These findings indicate that the model utilises contextual
information extracted by the LLM. However, impurity-based
importance does not directly establish predictive improvement.

## 6. LLM Feature Ablation Study

The ablation study compares Random Forest models trained
with and without LLM-derived predictors.

Both configurations retain the same selected hyperparameters,
training and testing partitions, random seed and evaluation
metrics.

| Metric | Without LLM | With LLM |
|---|---:|---:|
| Predictors | 60 | 84 |
| PR-AUC | 0.8695 | 0.9215 |
| Precision | 0.9062 | 0.8929 |
| Recall | 0.6591 | 0.5682 |
| F1-score | 0.7632 | 0.6944 |
| ROC-AUC | 0.9920 | 0.9955 |
| True negatives | 989 | 989 |
| False positives | 3 | 3 |
| False negatives | 15 | 19 |
| True positives | 29 | 25 |

Including LLM-generated features increased PR-AUC by
5.20 percentage points and ROC-AUC by 0.35 percentage points.

However, precision, recall and F1-score decreased at the
default classification threshold.

The findings suggest that LLM-generated features improve
transaction risk ranking under the selected configuration,
but do not necessarily improve classification at the
default threshold.

## 7. Deliverables

| File | Description |
|---|---|
| notebooks/Random_Forest_AML.ipynb | Complete modelling workflow |
| results/rf_preds.csv | Selected model predictions |
| results/random_forest/model_comparison.csv | Baseline and optimised results |
| results/random_forest/model_selection.csv | Cross-validation comparison |
| results/random_forest/hyperparameter_search.csv | Search results |
| results/random_forest/model_configuration.json | Selected model configuration |
| results/random_forest/feature_importance.csv | Individual predictor importance |
| results/random_forest/feature_group_importance.csv | Importance by source |
| results/random_forest/llm_feature_importance.csv | Aggregated LLM importance |
| results/random_forest/ablation_results.csv | Ablation evaluation results |
| results/random_forest/ablation_comparison.csv | Ablation performance differences |

Five supporting visualisations are also available in
`results/random_forest/`.

The trained model is saved locally as
`models/random_forest.joblib` and excluded from Git tracking.

## 8. Reproducibility

1. Install the project dependencies.
2. Ensure the shared preprocessed datasets are available.
3. Open `notebooks/Random_Forest_AML.ipynb`.
4. Select the project Python environment.
5. Run all notebook cells sequentially.

The modelling workflow does not require additional LLM
inference because the extracted features are already
included in the preprocessed datasets.

## 9. Limitations

- Synthetic data may not fully represent real-world AML patterns.
- Cross-validation performance varies across account groups.
- Shared preprocessing is fitted before cross-validation.
- Hyperparameter optimisation is limited to 20 sampled configurations.
- The selected cross-validation score may be optimistic due to
  hyperparameter selection using the same folds.
- Testing results were inspected before the final model
  selection procedure was established.
- Impurity-based importance may favour continuous or
  high-cardinality predictors.
- The non-LLM ablation model is not independently optimised.
- The effective number of predictors considered per split
  changes when LLM-derived predictors are removed.
- The default classification threshold may not be optimal
  for suspicious transaction detection.

## 10. Conclusion

Random Forest demonstrated strong suspicious transaction
ranking performance on the synthetic AML dataset.

The optimised model achieved a testing PR-AUC of 0.9215
and ROC-AUC of 0.9955.

LLM-derived predictors accounted for 26.72% of total
impurity-based feature importance and increased PR-AUC
by 5.20 percentage points in the ablation study.

However, reduced recall highlights the importance of
considering classification thresholds and operational
requirements when applying AML detection models.
