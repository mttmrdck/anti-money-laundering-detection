# 05. Logistic Regression & MLP Modeling (AI Usage Log)

## Overview
- **Notebook:** `notebooks/logreg_mlp.ipynb`
- **Outputs:**
  - `results/lr_preds.csv`
  - `results/mlp_preds.csv`
  - `results/logreg_feature_importance.png`
- **AI Tool Used:** Gemini

## Purpose
Used Gemini as a technical reference for verifying cross-validation methodology, aligning the modeling pipeline with the team's preprocessing module, and reviewing best practices for reproducible outputs.

## Summary of Guidance
1. **Cross-Validation Alignment (`StratifiedGroupKFold`)**
   - Consulted on best practices for preventing account-level data leakage by structuring 5-fold cross-validation with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `account_id`.
   - Verified how to align the grouping indices consistently with the shared preprocessing pipeline (`src/preprocess.py`) and the benchmark setup in `XGBoost_AML.ipynb`.

2. **Pipeline Verification & Output Standardization**
   - Confirmed reproducibility checks before exporting final model predictions (`lr_preds.csv`, `mlp_preds.csv`) and the feature importance visualization (`logreg_feature_importance.png`).

3. **Version Control Workflow**
   - Reviewed Git branch management steps for updating the `feature/logreg-mlp` branch and documenting changes cleanly.
