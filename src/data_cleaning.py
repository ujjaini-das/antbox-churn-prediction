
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
    df["Customer ID"] = pd.to_numeric(
        df["Customer ID"], errors="coerce"
    )
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )
    df["Revenue"] = df["Quantity"] * df["Price"]

    positive_sales_mask = (
        ~df["Invoice"].str.startswith("C", na=False)
        & (df["Quantity"] > 0)
        & (df["Price"] > 0)
        & df["InvoiceDate"].notna()
    )

    revenue_before = float(
        df.loc[positive_sales_mask, "Revenue"].sum()
    )

    missing_id_positive_revenue = float(
        df.loc[
            positive_sales_mask & df["Customer ID"].isna(),
            "Revenue"
        ].sum()
    )

    removed_records = []
    removal_counts = {}
    removal_revenue = {}

    def remove_rows(mask, reason):
        nonlocal df

        mask = mask.fillna(False)
        count = int(mask.sum())
        removal_counts[reason] = count
        removal_revenue[reason] = float(
            df.loc[mask, "Revenue"].sum()
        )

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
    cleaned_revenue = float(df["Revenue"].sum())

    quarterly = (
        df.groupby(["Year", "Quarter"])
        .agg(
            revenue=("Revenue", "sum"),
            invoice_lines=("Invoice", "count"),
            customers=("Customer ID", "nunique")
        )
        .reset_index()
    )

    quarterly_records = []

    for _, row in quarterly.iterrows():
        quarterly_records.append({
            "year": int(row["Year"]),
            "quarter": int(row["Quarter"]),
            "revenue": round(float(row["revenue"]), 2),
            "invoice_lines": int(row["invoice_lines"]),
            "customers": int(row["customers"])
        })

    annual_q4_analysis = []

    for year, group in quarterly.groupby("Year"):
        q4 = group.loc[group["Quarter"] == 4, "revenue"]
        q1_q3 = group.loc[group["Quarter"].isin([1, 2, 3]), "revenue"]

        if len(q4) and len(q1_q3) == 3:
            q4_revenue = float(q4.iloc[0])
            average_other_quarters = float(q1_q3.mean())

            annual_q4_analysis.append({
                "year": int(year),
                "q4_revenue": round(q4_revenue, 2),
                "average_q1_q3_revenue": round(
                    average_other_quarters, 2
                ),
                "q4_uplift_percentage": round(
                    (
                        q4_revenue / average_other_quarters - 1
                    ) * 100,
                    2
                )
            })

    revenue_reconciled = np.isclose(
        revenue_before,
        cleaned_revenue + missing_id_positive_revenue,
        atol=0.01
    )

    report = {
        "rows_in": int(original_rows),
        "cancellation_rows_removed": removal_counts.get(
            "cancellation", 0
        ),
        "invalid_rows_removed": removal_counts.get(
            "invalid_transaction", 0
        ),
        "missing_customer_id_rows_removed": removal_counts.get(
            "missing_customer_id", 0
        ),
        "rows_removed_total": int(rows_removed),
        "rows_retained": int(len(df)),
        "row_reconciliation_check": bool(
            original_rows == len(df) + rows_removed
        ),
        "revenue_removed_by_reason": {
            reason: round(value, 2)
            for reason, value in removal_revenue.items()
        },
        "positive_sales_revenue_before_cleaning": round(
            revenue_before, 2
        ),
        "positive_sales_revenue_removed_missing_customer_id": round(
            missing_id_positive_revenue, 2
        ),
        "cleaned_revenue": round(cleaned_revenue, 2),
        "revenue_difference": round(
            revenue_before - cleaned_revenue, 2
        ),
        "positive_sales_revenue_reconciliation_check": bool(
            revenue_reconciled
        ),
        "unique_customers": int(df["Customer ID"].nunique()),
        "unique_countries": int(df["Country"].nunique()),
        "date_start": str(df["InvoiceDate"].min()),
        "date_end": str(df["InvoiceDate"].max()),
        "wholesale_analysis": {},
        "multi_country_analysis": {},
        "seasonality_analysis": {
            "quarterly_revenue": quarterly_records,
            "q4_comparison": annual_q4_analysis
        }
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
        q4_invoice_lines=("IsQ4", "sum"),
        q4_revenue=("Revenue", lambda x: x[
            df.loc[x.index, "IsQ4"] == 1
        ].sum())
    ).reset_index()

    country_mode = (
        df.groupby("Customer ID")["Country"]
        .agg(
            lambda x: x.mode().iloc[0]
            if not x.mode().empty else "Unknown"
        )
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
        customers["monetary"]
        / customers["frequency"].replace(0, np.nan)
    )

    customers["q4_share"] = (
        customers["q4_invoice_lines"]
        / customers["invoice_lines"].replace(0, np.nan)
    )

    customers["q4_revenue_share"] = (
        customers["q4_revenue"]
        / customers["monetary"].replace(0, np.nan)
    )

    wholesale_threshold = customers["monetary"].quantile(0.99)

    customers["is_top_1pct_spender"] = (
        customers["monetary"] >= wholesale_threshold
    ).astype(int)

    customers["is_multi_country"] = (
        customers["country_count"] > 1
    ).astype(int)

    top_spenders = customers["is_top_1pct_spender"] == 1
    multi_country = customers["is_multi_country"] == 1

    total_revenue = float(customers["monetary"].sum())
    wholesale_revenue = float(
        customers.loc[top_spenders, "monetary"].sum()
    )

    report = {
        "wholesale_analysis": {
            "method": "Top 1% of customers by total monetary value",
            "threshold": round(float(wholesale_threshold), 2),
            "top_spender_customers": int(top_spenders.sum()),
            "top_spender_revenue": round(wholesale_revenue, 2),
            "top_spender_revenue_share_percentage": round(
                wholesale_revenue / total_revenue * 100, 2
            ) if total_revenue else 0.0,
            "treatment": (
                "Flagged and retained separately; legitimate high-value "
                "customers are not removed or capped."
            )
        },
        "multi_country_analysis": {
            "multi_country_customers": int(multi_country.sum()),
            "multi_country_customer_share_percentage": round(
                multi_country.mean() * 100, 2
            ),
            "maximum_countries_per_customer": int(
                customers["country_count"].max()
            )
        }
    }

    return customers.replace(
        [np.inf, -np.inf], np.nan
    ), report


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
    customers, customer_report = create_customer_table(clean)

    report.update(customer_report)

    save_outputs(clean, removed, customers, report)

    print("\nDATA CLEANING COMPLETE")
    print(json.dumps(report, indent=4))

    print("\nCustomer table shape:", customers.shape)
    print("Unique customers:", customers["Customer ID"].nunique())
    print(
        "One row per customer:",
        customers["Customer ID"].is_unique
    )


if __name__ == "__main__":
    main()
