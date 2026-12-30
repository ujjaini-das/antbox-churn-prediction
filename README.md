# AntBox Customer Retention & Budget Optimisation

An end-to-end customer analytics and machine learning project that predicts customer churn, evaluates retention strategies using chronological backtesting, and identifies high-value customers for targeted retention campaigns.

The project combines data cleaning, RFM analysis, Logistic Regression, temporal validation, business-oriented evaluation, and an interactive Streamlit dashboard.

## Project Overview

Customer churn can lead to lost revenue and inefficient marketing expenditure. This project uses historical retail transaction data to:

- Clean and prepare transaction-level data.
- Build customer-level behavioural features.
- Predict whether a customer will churn within the next 90 days.
- Evaluate models using an out-of-time testing strategy.
- Compare three customer retention policies.
- Optimise customer targeting under a limited campaign budget.
- Visualise results through an interactive dashboard.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pytest
- Git and GitHub

## Project Structure

```text
antbox-churn-prediction/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   ├── online_retail_II.xlsx
│   │   └── online_retail_ii.zip
│   │
│   └── processed/
│       ├── clean_transactions.parquet
│       ├── customer_table.csv
│       ├── removed_rows.csv
│       ├── backtest_train.csv
│       ├── backtest_test.csv
│       └── backtest_all_snapshots.csv
│
├── outputs/
│   ├── backtesting_report.json
│   ├── budget_optimisation_report.json
│   ├── churn_predictions.csv
│   ├── customer_targeting.csv
│   ├── data_quality_report.json
│   ├── feature_importance.csv
│   ├── model_comparison.csv
│   ├── model_metrics.json
│   ├── policy_comparison.csv
│   └── reliability_chart.png
│
├── src/
│   ├── data_cleaning.py
│   ├── backtesting.py
│   ├── modeling.py
│   └── budget_optimisation.py
│
├── tests/
│   └── test_backtesting.py
│
├── .github/
├── .gitignore
├── requirements.txt
└── README.md
```

## Part A: Data Cleaning and Preparation

The project uses the Online Retail II transaction dataset.

### Data Cleaning

The original dataset contained 1,067,371 transaction rows.

The cleaning pipeline performs:

- Cancellation transaction identification and removal.
- Invalid quantity and price filtering.
- Missing customer ID handling.
- Transaction revenue calculation.
- Customer-level aggregation.
- Revenue reconciliation.
- Wholesale customer identification.
- Country and seasonal purchasing analysis.

### Cleaning Results

| Metric | Result |
|---|---:|
| Original transactions | 1,067,371 |
| Cancellation rows removed | 22,951 |
| Invalid rows removed | 2,750 |
| Missing customer ID rows removed | 236,121 |
| Total rows removed | 261,822 |
| Cleaned transactions | 805,549 |
| Unique customers | 5,878 |
| Unique countries | 41 |

The cleaned dataset retains high-spending wholesale customers and flags them for analysis rather than automatically removing them.

The top 1% of customers by spending accounted for approximately 31.94% of cleaned revenue.

The resulting customer-level dataset is saved as:

`data/processed/customer_table.csv`

## Part B: Temporal Backtesting

To prevent data leakage, the project uses chronological backtesting rather than a random train-test split.

### Backtesting Configuration

| Parameter | Value |
|---|---:|
| Lookback window | 365 days |
| Prediction horizon | 90 days |
| Training cutoffs | December 2010, March 2011 |
| Testing cutoff | June 2011 |

Customer features are calculated using only transactions available before each cutoff date.

The churn label is determined from purchasing behaviour during the subsequent 90-day prediction window.

Cancellation information is handled chronologically so that future cancellation events do not incorrectly alter historical customer features.

### Backtesting Results

| Metric | Result |
|---|---:|
| Training rows | 8,542 |
| Testing rows | 4,338 |
| Training churn rate | 65.07% |
| Testing churn rate | 63.42% |

All feature-date and label-window leakage checks passed.

## Part C: Churn Prediction

Two approaches are evaluated:

1. RFM Baseline
2. Logistic Regression

### Features

The customer-level feature set includes:

- Recency
- Frequency
- Monetary value
- Total quantity
- Invoice lines
- Unique products
- Country count
- Average order value
- Repeat customer indicator

Count and monetary features are transformed using logarithmic scaling where appropriate.

The Logistic Regression pipeline includes median imputation, feature scaling, and model training.

### Model Evaluation

The models are evaluated using:

- PR-AUC
- ROC-AUC
- Brier Score
- Precision
- Recall
- F1 Score

### Results

| Metric | RFM Baseline | Logistic Regression |
|---|---:|---:|
| PR-AUC | 0.8483 | 0.8458 |
| ROC-AUC | 0.7929 | 0.7929 |
| Brier Score | 0.1870 | 0.1720 |
| Precision | 0.8191 | 0.7465 |
| Recall | 0.7259 | 0.9066 |
| F1 Score | 0.7697 | 0.8188 |

Logistic Regression achieves better Brier Score, recall, and F1 Score, while the RFM baseline achieves slightly better PR-AUC and precision.

Both approaches are retained for comparison instead of assuming that the machine learning model performs best on every metric.

A reliability chart is also generated to inspect probability calibration.

## Part D: Retention Budget Optimisation

The final stage converts churn predictions into customer retention decisions.

Three policies are compared:

### Policy A: Heuristic

Prioritises customers based on recency, selecting customers with a longer time since their last purchase.

### Policy B: Churn-only

Prioritises customers with the highest predicted churn probability.

### Policy C: Expected-value targeting

Prioritises customers based on estimated financial value and selects only customers with positive expected net value, subject to the campaign budget.

### Expected Value Calculation

```text
Expected Net Value =
    Churn Probability
    × Save Rate
    × Gross Margin
    × Last 90-Day Customer Spend
    - Retention Cost
```

### Default Business Assumptions

| Parameter | Value |
|---|---:|
| Currency | GBP (£) |
| Retention cost per customer | £15 |
| Gross margin | 30% |
| Assumed save rate | 25% |
| Customer contact budget | 10% |

These are configurable scenario assumptions, not measured campaign outcomes.

### Policy Comparison Results

| Policy | Customers Contacted | Expected Retained | Expected Net Profit |
|---|---:|---:|---:|
| A. Heuristic | 434 | 96.88 | -£6,510.00 |
| B. Churn-only | 434 | 99.39 | -£6,505.00 |
| C. Expected value | 434 | 58.07 | £13,844.67 |

The expected-value policy produces the highest estimated net profit under the selected assumptions.

Its estimated ROI is **212.67%**.

The expected number of retained customers is fractional because it represents a sum of probabilities rather than an observed customer count.

## Interactive Streamlit Dashboard

The project includes an interactive dashboard for exploring customer retention strategies.

### Dashboard Features

- Campaign budget configuration.
- Retention cost adjustment.
- Gross margin adjustment.
- Save-rate adjustment.
- Customer-level churn probability lookup.
- Expected net value calculation.
- Retention policy comparison.
- Expected net profit visualisation.
- Customer targeting preview.

The dashboard recalculates policy results when campaign assumptions are changed.

### Run the Dashboard

```bash
streamlit run app/app.py
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd antbox-churn-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Data Cleaning

```bash
python -m src.data_cleaning
```

### 5. Run Temporal Backtesting

```bash
python -m src.backtesting
```

### 6. Train and Evaluate Models

```bash
python -m src.modeling
```

### 7. Run Budget Optimisation

```bash
python -m src.budget_optimisation
```

### 8. Run Tests

```bash
python -m pytest -v
```

### 9. Launch Dashboard

```bash
streamlit run app/app.py
```

Run the pipeline in this order because later stages depend on the outputs generated by earlier stages.

## Testing

The project includes tests for temporal data integrity and leakage prevention.

The current test suite contains five passing tests covering:

- Features use only pre-cutoff transactions.
- Future purchases do not enter historical features.
- Future purchases determine the churn label.
- Feature dates remain before the cutoff.
- Late cancellations do not leak into historical features.

Latest test result:

```text
5 passed in 2.58s
```

## Key Limitations

- The assumed 25% save rate is not derived from an actual retention experiment.
- Gross margin and retention cost are configurable business assumptions.
- Expected profit is a scenario estimate, not a causal estimate of campaign impact.
- Customers with missing IDs are excluded from customer-level modelling.
- Historical transaction behaviour may not fully represent future customer behaviour.
- The dashboard evaluates an historical out-of-time test window; it is not a live production prediction service.

## Conclusion

This project demonstrates an end-to-end customer retention workflow, from raw transaction cleaning and leakage-safe backtesting to churn prediction, financial policy evaluation, and interactive customer targeting.

By combining predictive modelling with expected-value optimisation, the project demonstrates how customer analytics can support more informed retention decisions under a limited marketing budget.
