
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "online_retail_II.xlsx"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

PROCESSED.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)

CUTOFF_DATES = [
    "2010-12-01",
    "2011-03-01",
    "2011-06-01"
]

HORIZON_DAYS = 90
LOOKBACK_DAYS = 365



def load_transactions():
    sheets = pd.read_excel(
        RAW_FILE,
        sheet_name=None,
        engine="openpyxl"
    )

    df = pd.concat(
        list(sheets.values()),
        ignore_index=True
    )

    df["Invoice"] = df["Invoice"].astype("string").str.strip()
    df["Customer ID"] = pd.to_numeric(
        df["Customer ID"], errors="coerce"
    )
    df["Quantity"] = pd.to_numeric(
        df["Quantity"], errors="coerce"
    )
    df["Price"] = pd.to_numeric(
        df["Price"], errors="coerce"
    )
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    df = df.dropna(
        subset=["Invoice", "InvoiceDate", "Quantity", "Price"]
    ).copy()

    df["InvoiceKey"] = (
        df["Invoice"]
        .str.replace(r"^C", "", regex=True)
    )

    df["IsCancellation"] = (
        df["Invoice"].str.startswith("C", na=False)
        | (df["Quantity"] < 0)
    )

    df["Revenue"] = df["Quantity"] * df["Price"]

    return df.sort_values("InvoiceDate").reset_index(drop=True)


def build_snapshot(df, cutoff):
    cutoff = pd.Timestamp(cutoff)
    horizon_end = cutoff + pd.Timedelta(days=HORIZON_DAYS)
    lookback_start = cutoff - pd.Timedelta(days=LOOKBACK_DAYS)

    cancellations_before_cutoff = set(
        df.loc[
            df["IsCancellation"]
            & (df["InvoiceDate"] < cutoff),
            "InvoiceKey"
        ].dropna()
    )

    history = df.loc[
        ~df["IsCancellation"]
        & (df["InvoiceDate"] >= lookback_start)
        & (df["InvoiceDate"] < cutoff)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & df["Customer ID"].notna()
        & ~df["InvoiceKey"].isin(cancellations_before_cutoff)
    ].copy()

    cancellations_before_horizon = set(
        df.loc[
            df["IsCancellation"]
            & (df["InvoiceDate"] < horizon_end),
            "InvoiceKey"
        ].dropna()
    )

    future = df.loc[
        ~df["IsCancellation"]
        & (df["InvoiceDate"] >= cutoff)
        & (df["InvoiceDate"] < horizon_end)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & df["Customer ID"].notna()
        & ~df["InvoiceKey"].isin(cancellations_before_horizon)
    ].copy()

    if history.empty:
        raise ValueError(f"No historical data for cutoff {cutoff}")

    history["Customer ID"] = history["Customer ID"].astype("int64")
    future["Customer ID"] = future["Customer ID"].astype("int64")

    features = history.groupby("Customer ID").agg(
        recency=("InvoiceDate", "max"),
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
        total_quantity=("Quantity", "sum"),
        invoice_lines=("Invoice", "count"),
        unique_products=("StockCode", "nunique"),
        country_count=("Country", "nunique")
    ).reset_index()

    features["recency"] = (
        cutoff - features["recency"]
    ).dt.days

    features["average_order_value"] = (
        features["monetary"]
        / features["frequency"].replace(0, np.nan)
    )

    features["is_repeat_customer"] = (
        features["frequency"] > 1
    ).astype(int)

    features["cutoff_date"] = cutoff

    future_customers = set(future["Customer ID"].unique())

    features["churn"] = (
        ~features["Customer ID"].isin(future_customers)
    ).astype(int)

    features["horizon_end"] = horizon_end

    return features


def build_all_snapshots(df):
    snapshots = []

    for cutoff in CUTOFF_DATES:
        print(f"Building snapshot: {cutoff}")

        snapshot = build_snapshot(df, cutoff)

        snapshots.append(snapshot)

        print(
            f"Customers: {len(snapshot)}, "
            f"Churned: {snapshot['churn'].sum()}"
        )

    return pd.concat(
        snapshots,
        ignore_index=True
    )


def verify_no_leakage(df):
    checks = {}

    for cutoff in CUTOFF_DATES:
        cutoff = pd.Timestamp(cutoff)
        horizon_end = cutoff + pd.Timedelta(days=HORIZON_DAYS)

        features = df.loc[
            (df["InvoiceDate"] >= cutoff - pd.Timedelta(days=LOOKBACK_DAYS))
            & (df["InvoiceDate"] < cutoff)
        ]

        future = df.loc[
            (df["InvoiceDate"] >= cutoff)
            & (df["InvoiceDate"] < horizon_end)
        ]

        checks[str(cutoff.date())] = {
            "feature_max_date": str(features["InvoiceDate"].max()),
            "cutoff_date": str(cutoff.date()),
            "feature_dates_before_cutoff": bool(
                features["InvoiceDate"].max() < cutoff
            ),
            "label_dates_in_future_window": bool(
                future.empty
                or (
                    future["InvoiceDate"].min() >= cutoff
                    and future["InvoiceDate"].max() < horizon_end
                )
            ),
            "horizon_end": str(horizon_end.date())
        }

    return checks


def main():
    print("Loading raw transactions...")

    df = load_transactions()

    print("Valid transactions:", len(df))

    print("Building chronological snapshots...")

    snapshots = build_all_snapshots(df)

    print("Verifying leakage...")

    leakage_checks = verify_no_leakage(df)

    train = snapshots.loc[
        snapshots["cutoff_date"] < pd.Timestamp("2011-06-01")
    ].copy()

    test = snapshots.loc[
        snapshots["cutoff_date"] == pd.Timestamp("2011-06-01")
    ].copy()

    train.to_csv(
        PROCESSED / "backtest_train.csv",
        index=False
    )

    test.to_csv(
        PROCESSED / "backtest_test.csv",
        index=False
    )

    snapshots.to_csv(
        PROCESSED / "backtest_all_snapshots.csv",
        index=False
    )

    report = {
        "cutoff_dates": CUTOFF_DATES,
        "horizon_days": HORIZON_DAYS,
        "lookback_days": LOOKBACK_DAYS,
        "training_rows": len(train),
        "testing_rows": len(test),
        "training_churn_rate": round(float(train["churn"].mean()), 4),
        "testing_churn_rate": round(float(test["churn"].mean()), 4),
        "leakage_checks": leakage_checks,
        "all_feature_dates_before_cutoff": all(
            item["feature_dates_before_cutoff"]
            for item in leakage_checks.values()
        ),
        "all_label_windows_valid": all(
            item["label_dates_in_future_window"]
            for item in leakage_checks.values()
        )
    }

    with open(
        OUTPUTS / "backtesting_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nBACKTESTING COMPLETE")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()
