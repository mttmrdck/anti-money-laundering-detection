# XGBoost Modelling — Prompt and AI Usage Log

## 1. Tools Used

| Tool | Purpose |
|---|---|
| ChatGPT | Implementation guidance, code generation, hyperparameter tuning, interpretation of results, debugging and documentation |

## 2. XGBoost Implementation

The complete XGBoost implementation is maintained in `notebooks/XGBoost_AML.ipynb`.

### Model Training

The XGBoost classifier was trained using the unscaled training dataset containing 3,964 transactions and 84 input features.

Class imbalance was addressed using the `scale_pos_weight` parameter, calculated based on the ratio of normal to suspicious transactions.

### Cross-Validation

Five-fold Stratified Group Cross-Validation was implemented to evaluate model performance while preventing account-level data leakage.

Preprocessing and class weight calculations were performed independently within each training fold.

### Hyperparameter Tuning

A total of 16 hyperparameter combinations were evaluated using mean PR-AUC (AP) as the selection metric.

| Hyperparameter | Values Tested | Selected Value |
|---|---|---|
| learning_rate | 0.05, 0.1 | 0.1 |
| max_depth | 3, 5 | 3 |
| n_estimators | 100, 200 | 200 |
| subsample | 0.8, 1.0 | 0.8 |

The mean cross-validation PR-AUC (AP) improved from 0.7880 to 0.8381 following hyperparameter tuning.

### Model Evaluation

The final model was evaluated using the unseen testing dataset containing 1,036 transactions.

| Metric | Score |
|---|---:|
| Precision | 0.8077 |
| Recall | 0.9545 |
| F1-Score | 0.8750 |
| PR-AUC (AP) | 0.9530 |
| ROC-AUC | 0.9977 |

A confusion matrix and feature importance chart were generated to support model interpretation.

The final predictions and probability scores were exported to `results/xgb_preds.csv`.

## 3. Implementation Verification

The following checks were performed:

- Correct separation of input features and target variable.
- Account-based cross-validation to prevent account-level data leakage.
- Class weight calculation using training labels only.
- Evaluation of 16 hyperparameter combinations.
- Verification of evaluation metrics against exported predictions.
- Confirmation of 1,036 prediction records with no missing values.

## 4. ChatGPT Assistance Log

Date: 26 December 2026

Name: Aleeya Ummairah

Tool: ChatGPT

The following prompts are summarised from the original interactions.

### Initial Model Development

Prompt: Guide me step by step through the implementation of XGBoost using the preprocessed AML transaction dataset.

Purpose and output used: Assisted with loading the dataset, separating input features and target labels, generating training code and understanding the initial model configuration.

### Class Imbalance

Prompt: How can I handle class imbalance when training an XGBoost classifier?

Purpose and output used: Assisted with calculating the scale_pos_weight parameter and understanding its effect on minority-class learning.

### Cross-Validation and Data Leakage

Prompt: How can I perform cross-validation while preventing transactions belonging to the same account from appearing in both training and validation sets?

Purpose and output used: Assisted with implementing StratifiedGroupKFold, retrieving account IDs and performing preprocessing within individual folds.

### Hyperparameter Tuning

Prompt: Explain the purpose of the selected XGBoost hyperparameters and how to determine the best combination.

Purpose and output used: Assisted with selecting parameter ranges, generating the tuning implementation and comparing model performance using mean PR-AUC (AP).

### Model Evaluation

Prompt: How can I evaluate the final XGBoost model and interpret its classification results?

Purpose and output used: Assisted with calculating evaluation metrics, generating the confusion matrix and interpreting false positives and false negatives.

### Feature Importance

Prompt: How can I identify and visualise the most influential features in the trained XGBoost model?

Purpose and output used: Assisted with extracting feature importance scores, generating a horizontal bar chart and interpreting the contributions of transaction-based and LLM-generated features.

### Prediction Export and Verification

Prompt: How can I export model predictions and probability scores for comparison with other classification models?

Purpose and output used: Assisted with generating the prediction CSV, checking dataset dimensions, verifying evaluation results and reviewing the completed notebook for inconsistencies.
