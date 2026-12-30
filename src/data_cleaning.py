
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


def load_data():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_FILE}")

    sheets = pd.read_excel(
        RAW_FILE,
        sheet_name=None,
        engine="openpyxl"
    )

    frames = []

    for sheet_name, frame in sheets.items():
        frame["SourceSheet"] = str(sheet_name)
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def clean_data(df):
    original_rows = len(df)
    df = df.copy()

    df["Invoice"] = df["Invoice"].astype("string").str.strip()
    df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Revenue"] = df["Quantity"] * df["Price"]

    positive_sales_mask = (
        ~df["Invoice"].str.startswith("C", na=False)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & df["InvoiceDate"].notna()
    )

    revenue_before = float(df.loc[positive_sales_mask, "Revenue"].sum())

    removed_records = []
    removal_counts = {}

    def remove_rows(mask, reason):
        nonlocal df

        mask = mask.fillna(False)
        count = int(mask.sum())
        removal_counts[reason] = count

        if count:
            removed_part = df.loc[mask].copy()
            removed_part["RemovalReason"] = reason
            removed_records.append(removed_part)

        df = df.loc[~mask].copy()

    cancellation_mask = (
        df["Invoice"].str.startswith("C", na=False)
        | (df["Quantity"] < 0)
    )

    remove_rows(cancellation_mask, "cancellation")

    invalid_mask = (
        df["Invoice"].isna()
        | df["InvoiceDate"].isna()
        | df["Quantity"].isna()
        | df["Price"].isna()
        | (df["Quantity"] <= 0)
        | (df["Price"] <= 0)
    )

    remove_rows(invalid_mask, "invalid_transaction")

    remove_rows(
        df["Customer ID"].isna(),
        "missing_customer_id"
    )

    df["Customer ID"] = df["Customer ID"].astype("int64")
    df["Revenue"] = df["Quantity"] * df["Price"]

    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["Quarter"] = df["InvoiceDate"].dt.quarter
    df["IsQ4"] = (df["Quarter"] == 4).astype(int)

    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    removed_df = (
        pd.concat(removed_records, ignore_index=True)
        if removed_records
        else pd.DataFrame()
    )

    rows_removed = sum(removal_counts.values())

    report = {
        "rows_in": int(original_rows),
        "cancellation_rows_removed": removal_counts.get("cancellation", 0),
        "invalid_rows_removed": removal_counts.get("invalid_transaction", 0),
        "missing_customer_id_rows_removed": removal_counts.get("missing_customer_id", 0),
        "rows_removed_total": int(rows_removed),
        "rows_retained": int(len(df)),
        "row_reconciliation_check": bool(
            original_rows == len(df) + rows_removed
        ),
        "positive_sales_revenue_before_cleaning": round(revenue_before, 2),
        "cleaned_revenue": round(float(df["Revenue"].sum()), 2),
        "revenue_difference": round(
            revenue_before - float(df["Revenue"].sum()), 2
        ),
        "unique_customers": int(df["Customer ID"].nunique()),
        "unique_countries": int(df["Country"].nunique()),
        "date_start": str(df["InvoiceDate"].min()),
        "date_end": str(df["InvoiceDate"].max())
    }

    return df, removed_df, report


def create_customer_table(df):
    customers = df.groupby("Customer ID").agg(
        first_purchase=("InvoiceDate", "min"),
        last_purchase=("InvoiceDate", "max"),
        frequency=("Invoice", "nunique"),
        monetary=("Revenue", "sum"),
        total_quantity=("Quantity", "sum"),
        invoice_lines=("Invoice", "count"),
        country_count=("Country", "nunique"),
        q4_invoice_lines=("IsQ4", "sum")
    ).reset_index()

    country_mode = (
        df.groupby("Customer ID")["Country"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown")
        .rename("primary_country")
        .reset_index()
    )

    customers = customers.merge(
        country_mode,
        on="Customer ID",
        how="left"
    )

    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    customers["recency"] = (
        reference_date - customers["last_purchase"]
    ).dt.days

    customers["customer_lifetime_days"] = (
        customers["last_purchase"] - customers["first_purchase"]
    ).dt.days

    customers["average_order_value"] = (
        customers["monetary"] /
        customers["frequency"].replace(0, np.nan)
    )

    customers["q4_share"] = (
        customers["q4_invoice_lines"] /
        customers["invoice_lines"].replace(0, np.nan)
    )

    wholesale_threshold = customers["monetary"].quantile(0.99)

    customers["is_top_1pct_spender"] = (
        customers["monetary"] >= wholesale_threshold
    ).astype(int)

    customers["is_multi_country"] = (
        customers["country_count"] > 1
    ).astype(int)

    return customers.replace([np.inf, -np.inf], np.nan)


def save_outputs(clean, removed, customers, report):
    clean = clean.copy()

    for column in clean.select_dtypes(include=["object"]).columns:
        clean[column] = clean[column].astype("string")

    clean.to_parquet(
        PROCESSED / "clean_transactions.parquet",
        index=False,
        engine="pyarrow"
    )

    removed.to_csv(
        PROCESSED / "removed_rows.csv",
        index=False
    )

    customers.to_csv(
        PROCESSED / "customer_table.csv",
        index=False
    )

    with open(
        OUTPUTS / "data_quality_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)


def main():
    print("Loading dataset...")
    raw = load_data()

    print("Original rows:", len(raw))

    print("Cleaning transactions...")
    clean, removed, report = clean_data(raw)

    print("Creating customer table...")
    customers = create_customer_table(clean)

    print("Saving outputs...")
    save_outputs(clean, removed, customers, report)

    print("\nDATA CLEANING COMPLETE")
    print(json.dumps(report, indent=4))

    print("\nCustomer table shape:", customers.shape)
    print("Unique customers:", customers["Customer ID"].nunique())


if __name__ == "__main__":
    main()
