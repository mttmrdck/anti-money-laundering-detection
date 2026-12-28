# Random Forest Development — AI Usage Log

## 1. Tools Used

| Tool | Purpose |

1. ChatGPT: Implementation guidance, code assistance, result interpretation and documentation

## 2. AI-Assisted Development

ChatGPT was used to assist with the following development tasks:

- Understanding the shared preprocessing methodology.
- Preparing predictors and target variables.
- Identifying LLM-derived predictor columns.
- Configuring the baseline Random Forest.
- Implementing reusable evaluation functions.
- Recovering account groups for cross-validation.
- Designing the hyperparameter search.
- Interpreting baseline and optimised model performance.
- Establishing a cross-validation-based model selection criterion.
- Implementing feature importance analysis.
- Designing the LLM feature ablation study.
- Exporting model predictions and evaluation results.
- Preparing technical documentation.

## 3. AI Usage Record

Date: 28/12/2026
Tool/Model: ChatGPT
Exact Prompt: Guide me in doing the random forest.
Purpose: Random Forest Guidance.



## 4. Human Oversight

The implementation was executed locally by the assigned
group member using the shared project datasets.

Model outputs were reviewed throughout development. Performance decreases following hyperparameter optimisation and the inclusion of LLM features were retained and reported rather than selectively excluded.

No additional LLM inference was required during Random Forest training because the LLM-generated features were already available in the preprocessed datasets.

## 5. Reproducibility

The Random Forest implementation, hyperparameters, evaluation results and supporting visualisations are documented in the project repository.

The random seed is fixed at 42 to support reproducibility.
