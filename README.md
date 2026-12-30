# AntBox Customer Retention & Budget Optimisation

An end-to-end customer churn prediction and retention optimisation project using Python, machine learning, temporal backtesting and Streamlit.

## Project Links

- **GitHub Repository:** https://github.com/ujjaini-das/antbox-churn-prediction
- **Live Dashboard:** https://antbox-churn-prediction-3k4qe275s5rxewbqcqmhdf.streamlit.app

## Overview

This project analyses historical retail transactions to identify customers at risk of churning and optimise customer retention campaigns under a limited marketing budget.

The solution includes:

- Transaction data cleaning and quality analysis.
- Customer-level feature engineering.
- Leakage-safe temporal backtesting.
- Churn prediction using Logistic Regression.
- Comparison against an RFM baseline.
- Model evaluation and calibration analysis.
- Retention campaign budget optimisation.
- Interactive Streamlit dashboard.

## Technology Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualisation:** Matplotlib
- **Dashboard:** Streamlit
- **Testing:** Pytest
- **Version Control:** Git and GitHub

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
│   ├── data_quality_report.json
│   ├── backtesting_report.json
│   ├── model_comparison.csv
│   ├── model_metrics.json
│   ├── churn_predictions.csv
│   ├── feature_importance.csv
│   ├── reliability_chart.png
│   ├── policy_comparison.csv
│   ├── customer_targeting.csv
│   └── budget_optimisation_report.json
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
├── .gitignore
├── requirements.txt
└── README.md
```

## Methodology

### 1. Data Cleaning and Quality Analysis

The project uses the Online Retail II transaction dataset.

The cleaning pipeline performs:

- Missing customer ID handling.
- Cancellation and invalid transaction removal.
- Quantity and price validation.
- Duplicate and data consistency checks.
- Customer-level aggregation.
- Revenue reconciliation.
- Wholesale customer analysis.
- Multi-country customer analysis.
- Quarterly revenue and seasonality analysis.

**Cleaning results:**

| Metric | Result |
|---|---:|
| Original transactions | 1,067,371 |
| Removed rows | 261,822 |
| Retained transactions | 805,549 |
| Unique customers | 5,878 |
| Unique countries | 41 |
| Cleaned revenue | £17,743,429.18 |

Revenue reconciliation was performed to understand the financial impact of removed records. High-spending wholesale customers were retained and flagged for analysis rather than automatically removed.

### 2. Temporal Backtesting

A time-based evaluation approach was implemented to prevent future information from entering historical customer features.

Configuration:

- Prediction horizon: 90 days.
- Feature lookback: 365 days.
- Snapshot dates: December 2010, March 2011 and June 2011.

The December and March snapshots are used for training, while the June snapshot is held out for out-of-time testing.

Customer features are calculated using information available before each snapshot cutoff. Future purchasing behaviour is used only for label generation.

Cancellation handling also considers transaction timing to avoid using future cancellation information in historical features.

**Backtesting results:**

| Metric | Result |
|---|---:|
| Training rows | 8,542 |
| Testing rows | 4,338 |
| Training churn rate | 65.07% |
| Testing churn rate | 63.42% |

Automated tests verify feature-date boundaries, future purchase labelling and cancellation leakage prevention.

### 3. Churn Prediction

Two approaches are compared:

1. RFM Baseline
2. Logistic Regression

Customer features include:

- Recency
- Frequency
- Monetary value
- Total quantity
- Invoice lines
- Unique products
- Country count
- Average order value
- Repeat customer indicator

Count and monetary features are logarithmically transformed where appropriate.

The Logistic Regression pipeline uses median imputation, feature scaling and classification.

**Model evaluation results:**

| Metric | RFM Baseline | Logistic Regression |
|---|---:|---:|
| PR-AUC | 0.8483 | 0.8458 |
| ROC-AUC | 0.7929 | 0.7929 |
| Brier Score | 0.1870 | 0.1720 |
| Precision | 0.8191 | 0.7465 |
| Recall | 0.7259 | 0.9066 |
| F1 Score | 0.7697 | 0.8188 |

Logistic Regression achieves better recall, F1 score and Brier score, while the RFM baseline achieves slightly higher PR-AUC and precision.

A reliability chart is also generated to examine probability calibration.

### 4. Retention Budget Optimisation

Three customer targeting policies are compared:

- **Policy A — Heuristic:** Prioritises customers using recency.
- **Policy B — Churn-only:** Prioritises customers with the highest predicted churn probability.
- **Policy C — Expected value:** Prioritises customers based on expected net financial value and selects positive-value customers.

Expected net value is calculated as:

```text
Expected Net Value =
(Churn Probability × Save Rate × Gross Margin ×
Last 90-Day Spend) - Retention Cost
```

Campaign assumptions:

| Parameter | Default |
|---|---:|
| Customer budget | 10% |
| Retention cost per customer | £15 |
| Gross margin | 30% |
| Save rate | 25% |
| Test customers | 4,338 |
| Contact budget | 434 |

**Policy comparison:**

| Policy | Customers Contacted | Expected Net Profit | ROI |
|---|---:|---:|---:|
| A. Heuristic | 434 | -£6,510.00 | -100.00% |
| B. Churn-only | 434 | -£6,505.00 | -99.92% |
| C. Expected value | 434 | £13,844.67 | 212.67% |

Policy C produces the highest expected net profit under the selected assumptions.

The expected profit is a model-based estimate, not a measured causal campaign outcome.

### 5. Interactive Dashboard

The Streamlit dashboard provides:

- Campaign configuration through adjustable sliders.
- Customer and contact budget overview.
- Policy comparison.
- Expected net profit visualisation.
- Recommended retention policy.
- Individual customer lookup.
- Customer targeting preview.

Campaign settings include customer budget, retention cost, gross margin and save rate. Policy calculations update when these assumptions change.

Customer lookup displays predicted churn probability, expected net value, recommendation, recent spending and other relevant customer information.

## Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.

### 1. Clone the repository

```bash
git clone https://github.com/ujjaini-das/antbox-churn-prediction.git
cd antbox-churn-prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the pipeline

Execute the modules in order:

```bash
python -m src.data_cleaning
python -m src.backtesting
python -m src.modeling
python -m src.budget_optimisation
```

### 5. Run automated tests

```bash
python -m pytest -v
```

### 6. Launch the dashboard

```bash
streamlit run app/app.py
```

The dashboard will be available locally at:

```text
http://localhost:8501
```

## Deployment

The dashboard is deployed using Streamlit Community Cloud.

**Live Application:**

https://antbox-churn-prediction-3k4qe275s5rxewbqcqmhdf.streamlit.app

## Limitations

- The save rate, gross margin and retention cost are campaign assumptions and may differ from real business outcomes.
- Expected retention and profit values are estimates, not guaranteed results.
- Historical retail transactions may not fully represent future customer behaviour.
- Model performance is evaluated on an out-of-time test dataset and may change on new data.

## Author

**Ujjaini Das**

B.Tech — Computer Science and Engineering

GitHub: https://github.com/ujjaini-das
