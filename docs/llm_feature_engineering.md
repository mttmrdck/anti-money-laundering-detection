# LLM-Based Feature Engineering

## 1. Objective

The objective of this component is to extract structured features from unstructured transaction memos and customer profiles to support suspicious transaction detection.

## 2. Model Selection

- Model: Qwen2.5 1.5B
- Inference platform: Ollama
- Quantisation: Q4_K_M
- Approach: Few-shot prompting with structured JSON output
- Temperature: 0
- Random seed: 42
- Execution environment: Local inference

The model was selected due to its relatively small computational requirements and multilingual capabilities, allowing feature extraction to be performed locally without relying on a paid external API.

## 3. Input Data

The raw dataset contains 5,000 transactions belonging to 812 unique accounts.

The following attributes are used for feature extraction:

- transaction_memo
- occupation
- kyc_note
- declared_monthly_income (customer segmentation only)

Transaction and account identifiers are used exclusively for feature mapping and are not supplied to the LLM.

The target variable, is_suspicious, and the typology answer key are excluded from all LLM requests to prevent target leakage.

## 4. Data Preparation

Transaction memos are normalised by converting text to lowercase, removing numerical references and month names, and standardising whitespace.

Missing transaction memos are represented by empty strings, missing occupations are represented by Unknown, and missing declared monthly income values are retained as missing.

Customer profiles are consolidated at the account level to ensure consistent customer segmentation.

## 5. Feature Extraction Pipelines

### Pipeline A: Transaction Memo Classification

Input: Normalised transaction memo.

Outputs:

- memo_category: 13 transaction purpose categories, with additional blank and other categories.
- memo_vagueness: Ordinal score of 0 (specific), 1 (partly clear), or 2 (vague).

Blank memos are assigned the blank category and a vagueness score of 2 without LLM inference.

### Pipeline B: Customer Risk and Initial KYC Tone Classification

Inputs: Occupation and KYC note.

Outputs:

- occupation_risk: low, medium or high.
- kyc_risk_tone: neutral, cautious or concerning.

Occupation risk represents project-specific occupational risk categories, while KYC risk tone represents the level of concern expressed in the relationship manager's note.

### Pipeline B2: Independent KYC Tone Classification

Input: KYC note only.

Output:

- kyc_risk_tone: neutral, cautious or concerning.

The initial customer risk extraction pipeline produced inconsistent KYC tone classifications for 9 of the 29 unique KYC notes, despite instructions to assess KYC tone independently of occupation.

To address this issue, Pipeline B2 was introduced to classify each unique KYC note independently, without occupation information.

The pipeline reuses the existing KYC tone classification guidelines and adapts the original customer risk few-shot examples to include only KYC notes and their corresponding tone classifications.

The independently extracted KYC tone predictions replace the initial tone predictions from Pipeline B, while the original occupation risk predictions are retained.

This ensures that identical KYC notes receive consistent tone classifications across all transactions.

### Pipeline C: Customer Segmentation

Inputs: Occupation, KYC note and declared monthly income.

Output:

- customer_segment: retail, sme_business, student, high_net_worth, retiree_homemaker or unknown.

Customer segmentation is assigned at the account level.

## 6. Computational Optimisation

Duplicate input combinations are classified only once per pipeline and mapped back to the original transaction records.

| Pipeline | Unique LLM inputs |
|---|---:|
| A — Transaction memo | 172 |
| B — Customer risk | 288 |
| B2 — Independent KYC tone | 29 |
| C — Customer segmentation | 795 |
| **Total** | **1,284** |

The optimised extraction process requires 1,284 unique LLM classifications compared with 20,000 requests under a theoretical naive implementation executing four LLM requests for every transaction.

This represents a theoretical reduction of 93.58% in LLM requests, excluding cache reuse, retries and evaluation requests.

Blank transaction memos are classified deterministically without requiring LLM inference.

Persistent caching, structured output validation and retry mechanisms are implemented in `src/llm_features.py`.

Cache keys incorporate the pipeline identifier, model, inference settings, prompts and output schemas to prevent outdated classifications from being reused after configuration changes.

The independent KYC tone pipeline required only 29 additional unique classifications. Previously cached classifications from the other pipelines were retained, avoiding unnecessary repeated inference.

## 7. Prompt Evaluation and Refinement

An initial evaluation was conducted using 20 transaction records and 100 feature classifications.

The initial recorded overall agreement rate was 82%.

Prompt refinements focused on Malaysian transaction terminology, memo vagueness definitions and the distinction between occupation risk and general KYC concerns.

| Feature | Initial recorded agreement | Saved evaluation agreement |
|---|---:|---:|
| Memo category | 85% | 90% |
| Memo vagueness | 75% | 75% |
| Occupation risk | 65% | 80% |
| KYC risk tone | 95% | 95% |
| Customer segment | 90% | 90% |
| **Overall** | **82%** | **86%** |

The original preliminary evaluation files appear to have been overwritten during a subsequent notebook execution. Consequently, the exact prompt version associated with the saved evaluation results cannot be conclusively established.

The saved evaluation results are retained for transparency. However, the difference in agreement rates is not treated as conclusive evidence of improvement resulting from prompt refinement.

The preliminary evaluation served as a development-stage assessment to identify classification weaknesses before full-scale feature extraction.

## 8. Final Validation

The final extracted features were evaluated using 50 randomly selected transaction records, covering 250 feature classifications.

| Feature | Matches | Agreement |
|---|---:|---:|
| Memo category | 41/50 | 82% |
| Memo vagueness | 34/50 | 68% |
| Occupation risk | 43/50 | 86% |
| KYC risk tone | 49/50 | 98% |
| Customer segment | 46/50 | 92% |
| **Overall** | **213/250** | **85.2%** |

Reference classifications were prepared with AI assistance and require human review.

### 8.1 Independent KYC Tone Correction

The initial customer risk extraction pipeline produced inconsistent KYC tone classifications for 9 of the 29 unique KYC notes.

Following the introduction of Pipeline B2, all 29 unique KYC notes received consistent tone classifications.

| Metric | Before Pipeline B2 | After Pipeline B2 |
|---|---:|---:|
| Inconsistent KYC notes | 9/29 | 0/29 |
| KYC tone agreement | 92% | 98% |
| Overall agreement | 84% | 85.2% |
| Matching classifications | 210/250 | 213/250 |

The remaining four extracted features were unchanged.

The final KYC tone distribution across the 5,000 transaction records was:

| KYC risk tone | Transactions | Percentage |
|---|---:|---:|
| Neutral | 4,645 | 92.90% |
| Cautious | 78 | 1.56% |
| Concerning | 277 | 5.54% |
| **Total** | **5,000** | **100%** |

### 8.2 Classification Disagreement Analysis

Memo vagueness demonstrated the lowest agreement, accounting for 16 of the 37 classification disagreements. The model frequently classified recognisable transaction purposes as vague.

Other limitations included difficulty interpreting local terminology, ambiguous transaction purposes and occasional confusion between occupational risk and general customer risk.

The preliminary and final evaluations used different samples. Therefore, differences in agreement cannot be attributed solely to prompt refinement.

The same final validation sample was reused to assess the independent KYC tone correction. The observed improvement represents agreement on this sample rather than independently verified generalisation performance.

The final extracted features were retained for downstream machine learning experiments.

## 9. Final Output

File: data/processed/features_llm.csv

Dimensions: 5,000 rows and 6 columns.

Columns:

- transaction_id
- memo_category
- memo_vagueness
- occupation_risk
- kyc_risk_tone
- customer_segment

The feature dataset can be merged with the raw transaction dataset using transaction_id.

## 10. Limitations

- The small language model may misinterpret local terminology, abbreviations and ambiguous transaction descriptions.
- Memo vagueness remains the least reliable extracted feature, with an agreement rate of 68%.
- Reference classifications were prepared with AI assistance and involve subjective judgement.
- The final validation sample contains only 50 transaction records.
- The validation sample contains repeated memo patterns and customer profiles, reducing the diversity of evaluated inputs.
- Some feature categories are not represented in the validation sample.
- KYC risk tone agreement is influenced by the predominance of neutral notes.
- The same validation sample was reused to assess the independent KYC tone correction.
- Consistent KYC tone classifications do not necessarily guarantee correct classifications.
- The exact prompt version associated with the saved preliminary evaluation results cannot be conclusively established.
- Occupational risk categories are project-specific and do not constitute official regulatory risk classifications.
- Classification agreement does not directly establish suspicious transaction detection performance.

An ablation study will subsequently investigate whether incorporating the extracted features improves Random Forest performance by comparing models trained with and without LLM-generated features.