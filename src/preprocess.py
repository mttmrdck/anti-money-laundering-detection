"""Run python src/preprocess.py to rebuild the four AML modelling datasets."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

DATA = Path(__file__).resolve().parents[1] / "data"
TARGET = "is_suspicious"


def load_data(data_dir):
    raw = pd.read_csv(data_dir / "raw/raw_transactions.csv")
    llm = pd.read_csv(data_dir / "processed/features_llm.csv")
    key = "transaction_id"
    for table in (raw, llm):
        if table[key].isna().any() or not table[key].is_unique:
            raise ValueError("Missing or duplicate transaction IDs")
    if set(raw[key]) != set(llm[key]):
        raise ValueError("Transaction IDs differ between inputs")
    return raw.merge(llm, on=key, how="left", validate="one_to_one")


def add_features(df):
    df = df.copy()
    df["no_history_30d"] = df["avg_amount_30d"].isna().astype(int)
    df["amount_to_avg_ratio"] = df["amount_myr"] / df["avg_amount_30d"]
    df["near_threshold"] = (
        df["txn_type"].eq("cash_deposit")
        & df["amount_myr"].ge(22500) & df["amount_myr"].lt(25000)
    ).astype(int)

    # Look back within each account without using future transfers.
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["account_id", "timestamp"])
    incoming = df["txn_type"].isin(["cash_deposit", "transfer_in", "wire_in"])
    outgoing = df["txn_type"].isin(["transfer_out", "wire_out"])
    last_in = df["timestamp"].where(incoming).groupby(df["account_id"]).ffill()
    gap = df["timestamp"] - last_in
    df["in_out_24h"] = (
        outgoing & (gap > pd.Timedelta(0)) & (gap <= pd.Timedelta(hours=24))
    ).astype(int)
    return df


def split_accounts(df):
    groups = df["account_id"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    a, b = next(splitter.split(df, groups=groups))
    if set(groups.iloc[a]).intersection(groups.iloc[b]):
        raise ValueError("Account overlap between training and testing")
    return df.iloc[a].copy(), df.iloc[b].copy()


def encode(train, test):
    fill = {"avg_amount_30d": 0, "amount_to_avg_ratio": 0,
            "occupation": "Unknown",
            "declared_monthly_income": train["declared_monthly_income"].median()}
    drop = ["transaction_id", "account_id", "counterparty_id", "timestamp",
            "transaction_memo", "kyc_note"]
    ordinal = {
        "dest_country_risk": {"none": 0, "low": 1, "medium": 2, "high": 3},
        "occupation_risk": {"low": 0, "medium": 1, "high": 2},
        "kyc_risk_tone": {"neutral": 0, "cautious": 1, "concerning": 2},
    }
    nominal = ["txn_type", "channel", "occupation", "memo_category", "customer_segment"]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train = train.fillna(fill)
    test = test.fillna(fill)
    encoder.fit(train[nominal])

    def transform(frame):
        frame = frame.drop(columns=drop)
        for col, mapping in ordinal.items():
            frame[col] = frame[col].map(mapping)
        indicators = pd.DataFrame(
            encoder.transform(frame[nominal]), index=frame.index,
            columns=encoder.get_feature_names_out(nominal)
        )
        return pd.concat([frame.drop(columns=nominal), indicators], axis=1)

    return transform(train), transform(test)


def scale(train, test):
    train, test = train.copy(), test.copy()
    income = "declared_monthly_income"
    cols = ["amount_myr", "account_age_days", "txn_count_24h", "unique_recipients_7d",
            "avg_amount_30d", income, "amount_to_avg_ratio"]
    for frame in (train, test):
        frame[income] = np.log1p(frame[income])
    scaler = StandardScaler()
    train[cols] = scaler.fit_transform(train[cols])
    test[cols] = scaler.transform(test[cols])
    return train, test


def preprocess(data_dir=DATA):
    """Return four labelled tables and weights to apply during model fitting."""
    df = add_features(load_data(Path(data_dir)))
    train, test = encode(*split_accounts(df))
    train_scaled, test_scaled = scale(train, test)
    tables = {"train": train, "test": test,
              "train_scaled": train_scaled, "test_scaled": test_scaled}
    for name, frame in tables.items():
        if not frame.columns.equals(train.columns) or not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"Check columns or non-finite values in {name}")
    y = train[TARGET]
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    return tables, {0: float(weights[0]), 1: float(weights[1])}


if __name__ == "__main__":
    tables, weights = preprocess()
    for name, table in tables.items():
        table.to_csv(DATA / "processed" / f"{name}.csv", index=False)
        print(name, table.shape)
    print("Training class weights:", weights)
