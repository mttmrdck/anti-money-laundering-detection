# WIE3007 AML Project: Suspicious Transaction Detection

## Objective

This project detects suspicious bank transactions for Anti-Money Laundering (AML) monitoring, framed as a binary classification problem. We simulate a transaction dataset with planted laundering patterns, use an LLM to extract structured features from the free-text transaction memos and KYC notes, and then train and compare five machine learning models (Decision Tree, Random Forest, XGBoost, Logistic Regression and MLP) on the combined tabular and LLM-extracted features.

## Team

| Member | Role | Model |
|---|---|---|
| Member A | Team Leader & Data Engineer | Decision Tree (baseline) |
| Member B | LLM Feature Engineer | Random Forest |
| Member C | EDA & Evaluation Lead | XGBoost |
| Member D | Interpretation & Report Lead | Logistic Regression + MLP |

## Dataset

A synthetic dataset of **5,000 transactions** across **812 accounts** (January to June 2026), about **4.1% suspicious**, generated with seed 42.

| File | Contents |
|---|---|
| `data/raw/raw_transactions.csv` | The modelling dataset (18 columns, target `is_suspicious`) |
| `data/raw/typology_key.csv` | Which laundering typology or look-alike produced each row |
| `data/WIE3007_AML_Dataset.xlsx` | Excel copy of the dataset for browsing |
| `src/generate_data.py` | Generator script; run `python src/generate_data.py` from the repo root to rebuild `data/raw/` |

Column definitions, expected ranges, planted patterns and modelling rules are in [data_schema.md](data_schema.md), the single source of truth for the dataset. The [data card](docs/WIE3007_AML_Dataset_DataCard.pdf) is a summary of the dataset; where the two differ, `data_schema.md` wins.

> **Warning:** `typology_key.csv` is the answer key. Never use it, or the `typology` column, as a model feature. Use it only for analysis after modelling, such as checking which typologies a model misses.

## Folder structure

```text
.
├── data/
│   ├── raw/                # Simulated dataset
│   └── processed/          # Preprocessed and LLM-enriched data
│       ├── features_llm.csv
│       ├── train.csv
│       ├── test.csv
│       ├── train_scaled.csv
│       └── test_scaled.csv
├── docs/
│   ├── WIE3007_AML_Dataset_DataCard.pdf
│   ├── WIE3007_Task_Plan_AML.pdf
│   ├── llm_feature_engineering.md
│   └── random_forest.md
├── notebooks/
│   ├── WIE3007_AML_Project.ipynb
│   ├── LLM_Features.ipynb
│   ├── EDA_AML.ipynb
│   ├── Preprocessing_AML.ipynb
│   └── Random_Forest_AML.ipynb
├── src/
│   ├── generate_data.py    # Dataset simulation
│   ├── llm_features.py     # LLM feature extraction
│   ├── preprocess.py       # Encoding, scaling, train/test split
│   └── evaluate.py         # Shared evaluation metrics
├── prompts/
│   ├── 01_dataset_generation.md
│   ├── 02_llm_feature_extraction.md
│   ├── 03_eda.md
│   ├── 04_preprocessing.md
│   └── 05_random_forest.md
├── results/
│   ├── llm_evaluation/
│   ├── llm_validation/
│   ├── random_forest/      # RF metrics and visualisations
│   └── rf_preds.csv        # Selected RF model predictions
├── report/                 # Final report files
├── models/                 # Saved models (not committed)
├── data_schema.md          # Dataset definition and modelling rules
├── CONTRIBUTING.md         # Team git workflow
├── requirements.txt
└── .env.example            # Template for API keys
```

## Setup

1. Clone the repository and move into it.

2. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate it:

   ```bash
   # macOS / Linux
   source .venv/bin/activate

   # Windows
   .venv\Scripts\activate
   ```

4. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. If using an external API-based component, copy `.env.example` to `.env` and configure the required API key. Never commit `.env`.

   ```bash
   cp .env.example .env
   ```

   The local LLM feature extraction pipeline uses Ollama and does not require an external API key. This step is optional for local feature extraction and downstream model training using the existing feature dataset.

## Running the notebook

With the virtual environment active, start Jupyter from the repository root:

```bash
jupyter notebook notebooks/WIE3007_AML_Project.ipynb
```

Then choose **Kernel > Restart & Run All**. The notebook should run from top to bottom without errors, in section order: dataset simulation, LLM feature extraction, EDA, preprocessing, models, evaluation, interpretation.

## Further reading

- [data_schema.md](data_schema.md): the dataset definition and modelling rules
- [CONTRIBUTING.md](CONTRIBUTING.md): branching, pull requests and commit rules

## LLM Feature Extraction

The LLM feature extraction component uses Qwen2.5 1.5B through Ollama to generate five structured features from transaction memos and customer profiles.

The model runs locally using few-shot prompting, structured JSON output and persistent caching.

### Generated Features

| Feature | Description |
|---|---|
| `memo_category` | Transaction purpose classification |
| `memo_vagueness` | Ordinal score representing the clarity of a transaction memo |
| `occupation_risk` | Project-specific occupational risk classification |
| `kyc_risk_tone` | Level of concern expressed in the KYC note |
| `customer_segment` | Account-level customer segmentation |

### Extraction Pipelines

| Pipeline | Input | Output |
|---|---|---|
| A — Transaction memo | Normalised transaction memo | Memo category and vagueness |
| B — Customer risk | Occupation and KYC note | Occupation risk and initial KYC tone |
| B2 — Independent KYC tone | KYC note only | Final KYC risk tone |
| C — Customer segmentation | Occupation, KYC note and declared monthly income | Customer segment |

Pipeline B2 replaces the initial KYC tone predictions from Pipeline B to ensure consistent classifications across identical KYC notes.

Duplicate input combinations are classified only once per pipeline. This reduces the number of unique LLM classifications to 1,284, representing a theoretical reduction of 93.58% compared with a naive four-pipeline transaction-level implementation.

The target variable and typology information are excluded from all LLM requests to prevent target leakage.

### Generated Dataset

`data/processed/features_llm.csv`

The generated dataset contains 5,000 rows and six columns, consisting of the transaction identifier and five extracted features.

The dataset can be merged with the raw transaction dataset using `transaction_id`.

### Regenerating the Features

1. Install the Python dependencies using `pip install -r requirements.txt`.
2. Install and start Ollama.
3. Download the required model:

   ```bash
   ollama pull qwen2.5:1.5b
   ```

4. Open `notebooks/LLM_Features.ipynb`.
5. Restart the notebook kernel and execute the notebook from top to bottom.

Persistent caching is implemented in `src/llm_features.py` to support resumable extraction and avoid repeated LLM requests.

The cache is stored locally under `data/cache/` and is excluded from version control.

Ollama and an external API key are not required for downstream model training when using the existing extracted feature CSV.

### Validation

The final extraction pipeline achieved an overall agreement rate of **85.2%** across 250 AI-assisted reference classifications from 50 transaction records.

| Feature | Agreement |
|---|---:|
| Memo category | 82% |
| Memo vagueness | 68% |
| Occupation risk | 86% |
| KYC risk tone | 98% |
| Customer segment | 92% |
| **Overall** | **85.2%** |

Following the introduction of independent KYC tone classification, all 29 unique KYC notes received consistent tone classifications.

KYC tone agreement increased from 92% to 98%, while overall agreement increased from 84% to 85.2% on the same validation sample.

These results represent feature classification agreement rather than suspicious transaction detection performance.

The contribution of LLM-generated features to downstream
model performance was evaluated through a Random Forest
ablation study. Including LLM-derived features increased
PR-AUC from 0.8695 to 0.9215, although recall decreased
at the default classification threshold.

Further details are provided in the Random Forest section.

### Further Documentation

- [LLM Feature Engineering](docs/llm_feature_engineering.md): Detailed methodology, optimisation, validation results and limitations.
- [Prompt and AI Usage Log](prompts/02_llm_feature_extraction.md): Production prompt references, prompt development history and AI assistance disclosure.
- [LLM Feature Extraction Notebook](notebooks/LLM_Features.ipynb): Complete feature engineering workflow.
- [LLM Feature Extraction Module](src/llm_features.py): Reusable extraction functions, caching and structured output validation.

## Random Forest

Random Forest is implemented using the shared account-based
training and testing partitions, incorporating conventional
transaction features and LLM-generated contextual features.

### Model Development

- 3,964 training transactions and 1,036 testing transactions.
- 84 predictors, including 24 LLM-derived predictors.
- RandomizedSearchCV with 20 hyperparameter configurations.
- Five-fold Stratified Group K-Fold cross-validation.
- Average Precision (PR-AUC) as the primary evaluation metric.
- Final model selection based on training cross-validation.

### Model Performance

| Metric | Baseline | Optimised (Selected) |
|---|---:|---:|
| Mean CV PR-AUC | 0.7594 | 0.8065 |
| Test PR-AUC | 0.9338 | 0.9215 |
| Precision | 0.8780 | 0.8929 |
| Recall | 0.8182 | 0.5682 |
| F1-score | 0.8471 | 0.6944 |
| ROC-AUC | 0.9968 | 0.9955 |

The optimised model is selected based on its higher mean
cross-validation PR-AUC, despite the baseline achieving
better held-out testing performance.

### Feature Importance

LLM-derived predictors accounted for 26.72% of total
impurity-based feature importance, while conventional
predictors accounted for 73.28%.

| LLM Feature | Importance |
|---|---:|
| KYC risk tone | 10.16% |
| Customer segment | 8.87% |
| Memo category | 4.91% |
| Occupation risk | 1.59% |
| Memo vagueness | 1.19% |

KYC risk tone was the most influential LLM-generated
feature and the second-highest-ranking individual
predictor after transaction amount.

### LLM Feature Ablation

| Metric | Without LLM | With LLM |
|---|---:|---:|
| PR-AUC | 0.8695 | 0.9215 |
| Precision | 0.9062 | 0.8929 |
| Recall | 0.6591 | 0.5682 |
| F1-score | 0.7632 | 0.6944 |
| ROC-AUC | 0.9920 | 0.9955 |

Including LLM-derived features improved PR-AUC by
5.20 percentage points, indicating improved transaction
risk ranking under the selected model configuration.

However, recall and F1-score decreased at the default
classification threshold.

### Running the Random Forest Notebook

With the project virtual environment active, run:

```bash
jupyter notebook notebooks/Random_Forest_AML.ipynb
```

Restart the notebook kernel and execute all cells
sequentially.

The shared preprocessed datasets must be available in
`data/processed/`. Additional LLM inference and external
API keys are not required.

### Further Documentation

- [Random Forest Documentation](docs/random_forest.md): Model methodology, evaluation, feature importance, ablation study and limitations.
- [Random Forest Notebook](notebooks/Random_Forest_AML.ipynb): Complete modelling workflow.
- [AI Usage Log](prompts/05_random_forest.md): AI-assisted development disclosure.
- [Model Predictions](results/rf_preds.csv): Selected model predictions on the held-out testing dataset.
- [Evaluation Results and Visualisations](results/random_forest/): Performance metrics, hyperparameter search results and supporting figures.
