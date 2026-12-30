
from pathlib import Path
import math

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "outputs" / "customer_targeting.csv"

CURRENCY_SYMBOL = "£"

st.set_page_config(
    page_title="AntBox | Customer Retention",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    df["Customer ID"] = df["Customer ID"].astype("int64")
    return df


def evaluate_policy(name, ranked, budget, cost, margin, save_rate):
    selected = ranked.head(budget).copy()

    selected["expected_retained"] = (
        selected["predicted_churn_probability"] * save_rate
    )

    selected["expected_saved_revenue"] = (
        selected["expected_retained"]
        * selected["last_90_day_spend"]
    )

    selected["expected_gross_profit"] = (
        selected["expected_saved_revenue"] * margin
    )

    selected["campaign_cost"] = cost

    selected["expected_net_profit"] = (
        selected["expected_gross_profit"] - cost
    )

    total_cost = selected["campaign_cost"].sum()
    gross_profit = selected["expected_gross_profit"].sum()
    net_profit = selected["expected_net_profit"].sum()

    roi = net_profit / total_cost if total_cost else 0

    return {
        "Policy": name,
        "Customers contacted": len(selected),
        "Expected retained": selected["expected_retained"].sum(),
        "Campaign cost (£)": total_cost,
        "Expected gross profit (£)": gross_profit,
        "Expected net profit (£)": net_profit,
        "ROI (%)": roi * 100
    }, selected


st.title("AntBox Customer Retention Dashboard")
st.caption("Out-of-time churn prediction and retention budget optimisation")

try:
    data = load_data()
except FileNotFoundError:
    st.error("Customer targeting data not found. Run the budget optimisation script first.")
    st.stop()

if data.empty:
    st.error("Customer targeting data is empty.")
    st.stop()

st.sidebar.header("Campaign Settings")

budget_percentage = st.sidebar.slider(
    "Customer budget (%)",
    min_value=1,
    max_value=50,
    value=10
)

offer_cost = st.sidebar.slider(
    "Retention cost per customer (£)",
    min_value=1.0,
    max_value=100.0,
    value=15.0,
    step=1.0
)

margin = st.sidebar.slider(
    "Gross margin (%)",
    min_value=5,
    max_value=80,
    value=30
) / 100

save_rate = st.sidebar.slider(
    "Save rate (%)",
    min_value=1,
    max_value=75,
    value=25
) / 100

budget = math.ceil(
    len(data) * budget_percentage / 100
)

df = data.copy()

df["expected_net_value"] = (
    df["predicted_churn_probability"]
    * save_rate
    * margin
    * df["last_90_day_spend"]
    - offer_cost
)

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
        budget,
        offer_cost,
        margin,
        save_rate
    )

    results.append(result)
    selected_customers[name] = selected

comparison = pd.DataFrame(results)

st.subheader("Campaign overview")

col1, col2, col3 = st.columns(3)

col1.metric("Test customers", f"{len(df):,}")
col2.metric("Contact budget", f"{budget:,}")
col3.metric(
    "Positive-value customers",
    f"{int((df['expected_net_value'] > 0).sum()):,}"
)

st.divider()

st.subheader("Policy comparison")

st.dataframe(
    comparison.style.format({
        "Expected retained": "{:.2f}",
        "Campaign cost (£)": "£{:,.2f}",
        "Expected gross profit (£)": "£{:,.2f}",
        "Expected net profit (£)": "£{:,.2f}",
        "ROI (%)": "{:.2f}%"
    }),
    use_container_width=True,
    hide_index=True
)

st.subheader("Expected net profit")

chart_data = comparison.set_index("Policy")[
    "Expected net profit (£)"
]

st.bar_chart(chart_data)

best_index = comparison["Expected net profit (£)"].idxmax()
best_policy = comparison.loc[best_index]

st.success(
    f"Recommended policy: {best_policy['Policy']} | "
    f"Expected net profit: £{best_policy['Expected net profit (£)']:,.2f}"
)

st.caption(
    "Expected profit uses the selected save-rate and margin assumptions. "
    "It is not a measured causal campaign outcome."
)

st.divider()

st.subheader("Customer lookup")

customer_id = st.text_input(
    "Enter Customer ID",
    placeholder="Example: 12346"
)

if customer_id.strip():
    try:
        customer_id_value = int(customer_id.strip())

        customer = df.loc[
            df["Customer ID"] == customer_id_value
        ]

        if customer.empty:
            st.warning("Customer ID not found in the test window.")
        else:
            customer = customer.iloc[0]

            customer_ev = customer["expected_net_value"]

            target_ids = set(
                selected_customers["C. Expected value"]["Customer ID"]
            )

            decision = (
                "Target"
                if customer_id_value in target_ids
                else "Skip"
            )

            left, middle, right = st.columns(3)

            left.metric(
                "Churn probability",
                f"{customer['predicted_churn_probability']:.2%}"
            )

            middle.metric(
                "Expected net value",
                f"£{customer_ev:,.2f}"
            )

            right.metric(
                "Recommendation",
                decision
            )

            st.write(
                f"**Last-90-day spend:** "
                f"£{customer['last_90_day_spend']:,.2f}"
            )

            st.write(
                f"**Days since last purchase:** "
                f"{int(customer['recency'])}"
            )

            st.write(
                f"**Actual test-window churn:** "
                f"{'Yes' if customer['churn'] == 1 else 'No'}"
            )

            st.write(
                f"**RFM churn probability:** "
                f"{customer['rfm_churn_probability']:.2%}"
            )

    except ValueError:
        st.warning("Enter a valid numeric Customer ID.")

st.divider()

st.subheader("Customer targeting preview")

preview = df[
    [
        "Customer ID",
        "recency",
        "last_90_day_spend",
        "predicted_churn_probability",
        "expected_net_value"
    ]
].copy()

preview["Decision"] = preview["Customer ID"].isin(
    set(selected_customers["C. Expected value"]["Customer ID"])
).map({
    True: "Target",
    False: "Skip"
})

st.dataframe(
    preview.sort_values(
        "expected_net_value",
        ascending=False
    ).head(50).style.format({
        "last_90_day_spend": "£{:,.2f}",
        "predicted_churn_probability": "{:.2%}",
        "expected_net_value": "£{:,.2f}"
    }),
    use_container_width=True,
    hide_index=True
)
