## 4. ChatGPT Assistance Log

Date: 22 December 2026

Name: Aleeya Ummairah

Tool: ChatGPT

The following prompts are summarised from the original interactions.

### Initial Task Guidance

Prompt: Guide me through my assigned data preprocessing task step by step, explaining the purpose of each stage and how it contributes to the overall AML detection project.

Purpose and output used: Assisted with understanding the task requirements, identifying dependencies on other group members and planning the preprocessing workflow.

### Dataset Integration

Prompt: How can I combine the raw transaction dataset with the LLM-generated features while ensuring that the transaction IDs match correctly?

Purpose and output used: Assisted with implementing duplicate checks, transaction ID validation and one-to-one dataset merging using pandas.

### Feature Engineering

Prompt: How can I engineer meaningful features to identify unusual transaction behaviour and potential money laundering patterns?

Purpose and output used: Assisted with developing the transaction amount-to-average ratio, near-threshold cash deposit indicator and incoming and outgoing transaction indicator within 24 hours.

### Missing Value Handling

Prompt: What are suitable approaches for handling missing values in this dataset without affecting the original transaction behaviour?

Purpose and output used: Assisted with selecting appropriate imputation methods and retaining information about missing transaction history.

### Data Leakage Prevention

Prompt: How can I ensure that transactions belonging to the same account do not appear in both training and testing datasets?

Purpose and output used: Assisted with implementing an account-based train-test split using GroupShuffleSplit and verifying that no accounts overlap.

### Encoding and Standardisation

Prompt: Explain how ordinal encoding, one-hot encoding and standardisation should be applied to the dataset.

Purpose and output used: Assisted with selecting encoding techniques, applying numerical transformations and fitting preprocessing parameters using training data only.

### Class Imbalance

Prompt: How should class imbalance be handled when suspicious transactions represent only a small percentage of the dataset?

Purpose and output used: Assisted with calculating balanced class weights and understanding their application during model training.

### Debugging and Verification

Prompt: Review my preprocessing implementation and help identify any errors or inconsistencies before submission.

Purpose and output used: Assisted with troubleshooting missing values, checking dataset dimensions, verifying preprocessing outputs and reviewing notebook documentation.

### Reusable Python Script

Prompt: How can I convert the preprocessing workflow into a reusable Python script for other group members?

Purpose and output used: ChatGPT generated the reusable preprocessing script based on the completed notebook and assisted with testing its consistency against the notebook outputs.
