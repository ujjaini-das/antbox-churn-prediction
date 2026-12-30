
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from src.backtesting import load_transactions


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)

CURRENCY = "GBP"
RETENTION_COST = 15.0
GROSS_MARGIN = 0.30
SAVE_RATE = 0.25
BUDGET_PERCENTAGE = 0.10
CUTOFF_DATE = pd.Timestamp("2011-06-01")
SPEND_START = CUTOFF_DATE - pd.Timedelta(days=90)


def calculate_last_90_day_spend():
    transactions = load_transactions()

    cancelled_invoices = set(
        transactions.loc[
            transactions["IsCancellation"]
            & (transactions["InvoiceDate"] < CUTOFF_DATE),
            "InvoiceKey"
        ].dropna()
    )

    spend = transactions.loc[
        (~transactions["IsCancellation"])
        & (transactions["InvoiceDate"] >= SPEND_START)
        & (transactions["InvoiceDate"] < CUTOFF_DATE)
        & (transactions["Quantity"] > 0)
        & (transactions["Price"] > 0)
        & transactions["Customer ID"].notna()
        & (~transactions["InvoiceKey"].isin(cancelled_invoices))
    ].copy()

    spend["Customer ID"] = spend["Customer ID"].astype("int64")

    return spend.groupby("Customer ID")["Revenue"].sum()


def calculate_expected_value(df):
    return (
        df["predicted_churn_probability"]
        * SAVE_RATE
        * GROSS_MARGIN
        * df["last_90_day_spend"]
        - RETENTION_COST
    )


def evaluate_policy(name, ranked_customers, budget):
    selected = ranked_customers.head(budget).copy()

    selected["expected_retained_customers"] = (
        selected["predicted_churn_probability"] * SAVE_RATE
    )

    selected["expected_saved_revenue"] = (
        selected["predicted_churn_probability"]
        * SAVE_RATE
        * selected["last_90_day_spend"]
    )

    selected["expected_gross_profit"] = (
        selected["expected_saved_revenue"] * GROSS_MARGIN
    )

    selected["campaign_cost"] = RETENTION_COST

    selected["expected_net_profit"] = (
        selected["expected_gross_profit"]
        - selected["campaign_cost"]
    )

    total_cost = selected["campaign_cost"].sum()
    gross_profit = selected["expected_gross_profit"].sum()
    net_profit = selected["expected_net_profit"].sum()

    roi = (
        net_profit / total_cost
        if total_cost > 0
        else 0.0
    )

    return {
        "policy": name,
        "customers_contacted": int(len(selected)),
        "expected_retained_customers": float(
            selected["expected_retained_customers"].sum()
        ),
        "expected_saved_revenue": float(
            selected["expected_saved_revenue"].sum()
        ),
        "expected_gross_profit": float(gross_profit),
        "campaign_cost": float(total_cost),
        "expected_net_profit": float(net_profit),
        "roi": float(roi),
        "roi_percentage": float(roi * 100)
    }, selected


def main():
    print("Loading out-of-time test predictions...")

    predictions = pd.read_csv(
        OUTPUTS / "churn_predictions.csv"
    )

    test = pd.read_csv(
        ROOT / "data" / "processed" / "backtest_test.csv"
    )

    predictions["Customer ID"] = (
        predictions["Customer ID"].astype("int64")
    )

    test["Customer ID"] = (
        test["Customer ID"].astype("int64")
    )

    df = predictions.merge(
        test[
            [
                "Customer ID",
                "recency",
                "cutoff_date",
                "churn"
            ]
        ],
        on=["Customer ID", "cutoff_date", "churn"],
        how="inner",
        validate="one_to_one"
    )

    print("Calculating last-90-day customer spend...")

    spend = calculate_last_90_day_spend()

    df["last_90_day_spend"] = (
        df["Customer ID"]
        .map(spend)
        .fillna(0)
        .clip(lower=0)
    )

    df["expected_net_value"] = calculate_expected_value(df)

    budget = math.ceil(
        len(df) * BUDGET_PERCENTAGE
    )

    print("Test customers:", len(df))
    print("Contact budget:", budget)
    print("Currency:", CURRENCY)
    print("Last-90-day spend calculated.")

    policy_a = df.sort_values(
        ["recency", "Customer ID"],
        ascending=[False, True]
    )

    policy_b = df.sort_values(
        ["predicted_churn_probability", "Customer ID"],
        ascending=[False, True]
    )

    policy_c = df.loc[
        df["expected_net_value"] > 0
    ].sort_values(
        ["expected_net_value", "Customer ID"],
        ascending=[False, True]
    )

    results = []
    selected_customers = {}

    for name, ranked in [
        ("A. Heuristic", policy_a),
        ("B. Churn-only", policy_b),
        ("C. Expected value", policy_c)
    ]:
        result, selected = evaluate_policy(
            name,
            ranked,
            budget
        )

        results.append(result)
        selected_customers[name] = selected

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        OUTPUTS / "policy_comparison.csv",
        index=False
    )

    df["target_heuristic"] = 0
    df["target_churn_only"] = 0
    df["target_expected_value"] = 0

    for name, column in [
        ("A. Heuristic", "target_heuristic"),
        ("B. Churn-only", "target_churn_only"),
        ("C. Expected value", "target_expected_value")
    ]:
        ids = selected_customers[name]["Customer ID"]
        df.loc[df["Customer ID"].isin(ids), column] = 1

    df["recommendation"] = np.where(
        df["target_expected_value"] == 1,
        "Target",
        "Skip"
    )

    df.to_csv(
        OUTPUTS / "customer_targeting.csv",
        index=False
    )

    best_policy = comparison.loc[
        comparison["expected_net_profit"].idxmax()
    ]

    best_name = best_policy["policy"]
    best_profit = best_policy["expected_net_profit"]
    best_roi = best_policy["roi_percentage"]

    recommendation = [
        (
            f"The {best_name} policy is recommended because it produces "
            f"the highest expected net profit of £{best_profit:,.2f} "
            f"on the out-of-time test window."
        ),
        (
            f"It generates an expected ROI of {best_roi:.2f}% "
            f"after accounting for the £{RETENTION_COST:.2f} "
            f"retention cost per contacted customer."
        ),
        (
            "The biggest risk is that the 25% save rate is an assumed "
            "value and actual campaign effectiveness may differ; "
            "the expected profit is not a causal estimate."
        )
    ]

    report = {
        "currency": CURRENCY,
        "test_window": {
            "cutoff_date": str(CUTOFF_DATE.date()),
            "spend_start": str(SPEND_START.date()),
            "spend_end_exclusive": str(CUTOFF_DATE.date()),
            "test_customers": int(len(df))
        },
        "assumptions": {
            "retention_cost": RETENTION_COST,
            "gross_margin": GROSS_MARGIN,
            "save_rate": SAVE_RATE,
            "budget_percentage": BUDGET_PERCENTAGE,
            "maximum_customers_contacted": budget
        },
        "policies": results,
        "recommended_policy": best_name,
        "business_recommendation": recommendation
    }

    with open(
        OUTPUTS / "budget_optimisation_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4
        )

    print("\nPOLICY COMPARISON")
    print(
        comparison[
            [
                "policy",
                "customers_contacted",
                "expected_retained_customers",
                "campaign_cost",
                "expected_gross_profit",
                "expected_net_profit",
                "roi_percentage"
            ]
        ].to_string(index=False)
    )

    print("\nBUSINESS RECOMMENDATION")

    for sentence in recommendation:
        print(sentence)

    print("\nSaved:")
    print("outputs/policy_comparison.csv")
    print("outputs/customer_targeting.csv")
    print("outputs/budget_optimisation_report.json")


if __name__ == "__main__":
    main()
