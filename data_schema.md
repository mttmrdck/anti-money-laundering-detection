# Data Schema

This document defines the dataset to be simulated for the project. The generator (`src/generate_data.py`) must follow it, and any change to it goes through a pull request.

## Overview

- One row = one transaction.
- 5,000 transactions across 812 accounts.
- Target: `is_suspicious` (0/1), about 4% positive (roughly 200 rows).
- Output file: `data/raw/raw_transactions.csv` (18 columns).

## Columns

| Column | Data type | Description | Expected range / categories |
|---|---|---|---|
| `transaction_id` | string | Unique transaction identifier | `TXN000001` to `TXN005000`, unique |
| `account_id` | string | Account that made the transaction; the grouping key for the train/test split | `ACC00001` to `ACC00812`, 812 unique |
| `timestamp` | datetime | Date and time of the transaction | `YYYY-MM-DD HH:MM:SS`, within one 6-month window |
| `amount_myr` | float | Transaction amount in Malaysian Ringgit | 1.00 to 500,000.00, right-skewed (most under 5,000) |
| `txn_type` | categorical | Type of transaction | `cash_deposit`, `cash_withdrawal`, `transfer_in`, `transfer_out`, `wire_in`, `wire_out`, `e_wallet_topup`, `bill_payment` |
| `channel` | categorical | Channel used | `branch`, `ATM`, `CDM` (cash deposit machine), `online_banking`, `mobile_app` |
| `is_cross_border` | int (binary) | Whether the destination is outside Malaysia | 0 = domestic, 1 = cross-border |
| `dest_country_risk` | categorical | AML risk tier of the destination country | `none` for domestic transactions; `low`, `medium` or `high` for cross-border wires |
| `counterparty_id` | string | Other party to the transaction (sender or receiver). Not a model feature | `CP` + 6 digits, or `EMP` + 4 digits for salary payers |
| `account_age_days` | int | Age of the account at the time of the transaction | 1 to 7,300 (up to about 20 years) |
| `txn_count_24h` | int | Number of transactions by this account in the previous 24 hours, including this one | 1 to 50; typically 1 to 5 |
| `unique_recipients_7d` | int | Distinct recipients this account sent money to in the previous 7 days | 0 to 40; typically 0 to 5 |
| `avg_amount_30d` | float | Account's average transaction amount over the previous 30 days (MYR) | 1.00 to 300,000.00 (actual max in data: RM298,343.73). Blank in 1,994 rows: exactly the rows where the account had no earlier transaction in the previous 30 days, so the blank is intentional |
| `occupation` | categorical | Declared occupation of the account holder | 34 values: `Accountant`, `Bank Officer`, `Car Dealer`, `Civil Servant`, `Clerk`, `Company Director`, `Contractor`, `Doctor`, `Driver (e-hailing)`, `Engineer`, `Factory Operator`, `Graphic Designer`, `Hardware Shop Owner`, `Homemaker`, `Jewellery Shop Owner`, `Lecturer`, `Medical Specialist`, `Money Changer`, `Nurse`, `Online Seller`, `Part-time Worker`, `Pharmacist`, `Police Officer`, `Property Investor`, `Restaurant Owner`, `Retail Shop Owner`, `Retiree`, `Sales Executive`, `Software Developer`, `Student`, `Teacher`, `Technician`, `Trader (Import/Export)`, `Unemployed`. Blank for 8 accounts (63 rows) on purpose |
| `declared_monthly_income` | float | Monthly income declared at onboarding (MYR) | RM0 - 150,000 per month (actual max in data: RM135,400). Values above RM50,000 belong to the high-net-worth segment (Company Director, Property Investor, Medical Specialist) and are intentional, not errors. Do not cap or remove them; apply a log transform for Logistic Regression and MLP. A few accounts have missing income on purpose. |
| `transaction_memo` | text | Free-text reference entered by the customer | Short text, 1 to 4 words, e.g. "Gaji Jan". Blank in 194 rows on purpose (customers often skip the memo) |
| `kyc_note` | text | Bank officer's free-text note from customer due diligence | 1 to 3 sentences on source of funds, behaviour and documents |
| `is_suspicious` | int (binary) | Target label | 0 = normal, 1 = suspicious; about 4% positive |

## Planted laundering patterns

- **Structuring**: several cash deposits just below the RM25,000 reporting threshold (for example RM22,000 to RM24,900) made by the same account within a few days.
- **Rapid pass-through**: a large incoming amount followed within hours by outgoing transfers of nearly the same total, giving a high `txn_count_24h` and an `amount_myr` far above `avg_amount_30d`.
- **Mule accounts**: new accounts (low `account_age_days`) held by low-income occupations that suddenly send to many recipients (high `unique_recipients_7d`).
- **High-risk jurisdiction wires**: `txn_type = wire_out` with `is_cross_border = 1` and `dest_country_risk = high`, for large amounts and with vague memos.
- **Income mismatch**: `amount_myr` many times larger than `declared_monthly_income`, for example a student or retail worker moving RM80,000.

## LLM-extracted features (added later by Member B)

These columns are produced from the text columns and saved to `data/processed/`.

| Feature | Source | Type | Description | Expected values |
|---|---|---|---|---|
| `memo_category` | `transaction_memo` | categorical | Stated purpose of the transaction | 13 categories plus `blank` and `other` (see below) |
| `memo_vagueness` | `transaction_memo` | ordinal int | How vague or generic the memo is. Divide by 2 if a 0-1 scale is ever needed | 0 = specific, 1 = partly clear, 2 = vague/generic |
| `occupation_risk` | `occupation`, `kyc_note` | ordinal | AML risk associated with the occupation (cash-intensive or hard-to-verify income scores higher) | `low`, `medium`, `high` |
| `kyc_risk_tone` | `kyc_note` | ordinal | Level of concern expressed in the officer's note | `neutral`, `cautious`, `concerning` |
| `customer_segment` | `occupation`, `declared_monthly_income`, `kyc_note` | categorical | Account-level LLM label (one per `account_id`, not per transaction) | `retail`, `sme_business`, `student`, `high_net_worth`, `retiree_homemaker`, `unknown` |

### `memo_category` values

| category | examples |
|---|---|
| `salary_income` | salary, gaji, payroll, bonus, director fee, Salary SG, Upwork payment |
| `family_support` | duit dari mak, from abang, pocket money, allowance, for parents, kiriman keluarga |
| `gift_donation` | angpau, raya money, wedding gift, birthday gift, charity donation |
| `personal_spending` | makan, groceries, lunch money, parking, gym fee, concert ticket, netflix share, split bill dinner, renovation |
| `bills_utilities` | TNB bill, Air Selangor, Unifi, phone bill, Astro, cukai pintu, insurance, rent, sewa rumah |
| `education` | tuition adik, kids school fee, nursery fee, university fees, course fee |
| `loan_repayment` | bayar hutang, car loan, car instalment, PTPTN, housing loan settlement, loan |
| `business_trade` | INV/PO payments, supplier, stock, staff salary, SST, sales, daily sales, takings, COD, order, export/import |
| `investment_wealth` | dividend, unit trust, rental income, EPF withdrawal, property sale proceeds, inheritance, lawyer fee |
| `refund_reimbursement` | refund shopee, refund deposit, return money, insurance claim |
| `cash_ewallet` | cash deposit, withdraw, TNG reload, ShopeePay topup, Boost reload |
| `crypto_virtual_asset` | crypto topup, USDT |
| `vague_unclear` | payment, transfer, ok, -, tq, misc, for project, help friend, consultancy fee, profit share, capital injection |

Special values:

- `blank`: the memo is empty. Set directly in code, no LLM call.
- `other`: fallback only. The LLM must never invent new category names.

### `customer_segment` notes

Clustering is optional extra analysis in EDA and is not part of this feature.

### Implementation tips

- Classify unique values, not every row: normalise memos (remove digits and month names, lowercase), which gives about 238 unique patterns. Classify each once, then map back to all 5,000 rows. `kyc_note` has 29 unique values and `occupation` has 34.
- The LLM only receives text columns, never `is_suspicious` or `typology`.

## Rules

1. **Split by account, not by row.** Use `GroupShuffleSplit` with `groups=account_id`, an 80/20 split and `random_state=42`, so that no account appears in both train and test.
2. **The LLM never sees the label.** The LLM only receives these inputs: `transaction_memo`, `kyc_note`, `occupation`, and (for `customer_segment` only) `declared_monthly_income`. It never receives `is_suspicious` or `typology`.
3. **Label noise in the text.** About 30% of suspicious rows get normal-looking memos, so the text features help but cannot identify the label on their own.
4. **Metrics.** The main metrics are Recall, Precision, F1, PR-AUC and ROC-AUC. Accuracy is not a main metric because only about 4% of rows are positive.

## Schema changelog

2026-12-01 - Expanded `memo_category` from 8 to 13 categories + `blank`/`other` (everyday spending like groceries and concert tickets had no category); confirmed `memo_vagueness` as 0/1/2 and `customer_segment` as LLM-only categorical. The GitHub `data_schema.md` is the single source of truth; the planning PDF is superseded where they differ.
Updated LLM-input rule to include `declared_monthly_income` for `customer_segment`.

2026-12-02 - Corrected `declared_monthly_income` range from max RM50,000 to RM0-150,000 to match the generated data (high-net-worth segment). Values kept, not capped.

2026-12-02 - Aligned the columns table with the generated dataset: output file `raw_transactions.csv`, `account_id` range `ACC00001`-`ACC00812`, the real `txn_type` (8) and `channel` (5) values, `dest_country_risk = none` for domestic rows, added the missing `counterparty_id` row (18 columns), `avg_amount_30d` max and blanks, the 34 real occupations, `transaction_memo` length and blanks, and `wire` -> `wire_out` in the planted patterns.
