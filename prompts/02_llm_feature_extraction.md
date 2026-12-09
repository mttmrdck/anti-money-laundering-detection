# LLM Feature Extraction — Prompt and AI Usage Log

## 1. Tools Used

| Tool | Purpose |
|---|---|
| Qwen2.5 1.5B via Ollama | Local LLM-based feature extraction |
| ChatGPT | Implementation guidance, debugging, prompt development, reference classification assistance and documentation |

## 2. Production Feature Extraction Prompts

The complete production prompt templates are maintained in src/llm_features.py.

### Pipeline A — Transaction Memo Classification

- MEMO_SYSTEM_PROMPT
- MEMO_CATEGORY_GUIDELINES
- MEMO_VAGUENESS_GUIDELINES
- MEMO_FEW_SHOT_EXAMPLES
- build_memo_prompt()

### Pipeline B — Customer Risk and Initial KYC Tone Classification

- RISK_SYSTEM_PROMPT
- OCCUPATION_RISK_GUIDELINES
- KYC_TONE_GUIDELINES
- RISK_FEW_SHOT_EXAMPLES
- build_risk_prompt()

### Pipeline B2 — Independent KYC Tone Classification

- KYC_SYSTEM_PROMPT
- KYC_TONE_GUIDELINES
- KYC_TONE_FEW_SHOT_EXAMPLES
- build_kyc_tone_prompt()

Pipeline B2 reuses the existing KYC tone classification guidelines from Pipeline B.

The few-shot examples are adapted from RISK_FEW_SHOT_EXAMPLES by retaining only the KYC notes and their corresponding KYC tone classifications.

Only the KYC note is supplied as input. Occupation information is excluded to prevent it from influencing the tone classification.

The independently extracted KYC tone predictions replace the initial tone predictions from Pipeline B, while the original occupation risk predictions are retained.

### Pipeline C — Customer Segmentation

- SEGMENT_SYSTEM_PROMPT
- SEGMENT_GUIDELINES
- SEGMENT_FEW_SHOT_EXAMPLES
- build_segment_prompt()

All production prompts use structured JSON output schemas and exclude the target variable and typology information.

## 3. Prompt Development History

### Preliminary Development

Initial experiments investigated zero-shot prompting, structured JSON output and few-shot prompting.

The implementation was subsequently revised following the updated project data schema dated 1 December 2026.

### Updated Schema Implementation

The revised implementation introduced expanded memo categories, three extraction pipelines and account-level customer segmentation.

Separate structured JSON output schemas were developed for transaction memo classification, customer risk classification and customer segmentation.

### Prompt Refinement

Following the 20-record preliminary evaluation, additional instructions were introduced to address:

- Interpretation of Malaysian transaction terminology and abbreviations.
- Classification of commercial payments and personal expenses.
- Distinction between specific, partially informative and vague transaction memos.
- Default occupational risk classifications.
- Separation of occupational risk from general KYC concerns.

The initial recorded agreement rate was 82%, while the saved preliminary evaluation results demonstrate an agreement rate of 86%.

The exact prompt version associated with the saved results cannot be conclusively established because the original evaluation files appear to have been overwritten during a subsequent notebook execution.

### Independent KYC Tone Refinement

Following full-scale feature extraction, 9 of the 29 unique KYC notes were found to have inconsistent tone classifications across different occupations.

Pipeline B2 was introduced to address this issue through independent KYC tone classification.

The existing KYC tone guidelines were retained, while a dedicated system prompt, structured JSON schema and adapted few-shot examples were introduced.

The original Pipeline B was retained to preserve existing occupation risk classifications and cached results.

Only 29 additional unique LLM classifications were required.

Following this correction:

- All 29 unique KYC notes received consistent tone classifications.
- KYC tone agreement increased from 92% to 98% on the same validation sample.
- Overall feature classification agreement increased from 84% to 85.2%.
- The remaining four extracted features were unchanged.

The final production implementation consists of four extraction pipelines generating five unique features.

## 4. ChatGPT Assistance Log

Date: 27 November 2026
Tool: ChatGPT
Exact user prompt: Guide me step by step to do my task starting from pulling from github. Only guide, do not do everything for me and explain each step.
Purpose and output used: Assistance and understanding of the assignment
