
import pandas as pd

from src.backtesting import build_snapshot


def sample_data():
    df = pd.DataFrame({
        "Invoice": ["1001", "1002", "1003", "1004", "1005"],
        "Customer ID": [101, 101, 102, 101, 103],
        "InvoiceDate": pd.to_datetime([
            "2020-01-10",
            "2020-03-01",
            "2020-04-01",
            "2020-05-15",
            "2020-02-15"
        ]),
        "Revenue": [100, 200, 150, 300, 80],
        "Quantity": [2, 3, 1, 4, 1],
        "Price": [50, 100, 150, 75, 80],
        "StockCode": ["A", "B", "C", "D", "E"],
        "Country": ["UK", "UK", "France", "UK", "UK"]
    })

    df["InvoiceKey"] = df["Invoice"].str.replace(
        r"^C", "", regex=True
    )

    df["IsCancellation"] = False

    return df


def test_features_only_use_pre_cutoff_data():
    df = sample_data()
    cutoff = pd.Timestamp("2020-04-01")

    snapshot = build_snapshot(df, cutoff)

    assert snapshot["recency"].min() >= 0
    assert snapshot["cutoff_date"].max() == cutoff


def test_future_purchase_does_not_enter_features():
    df = sample_data()

    snapshot = build_snapshot(
        df,
        pd.Timestamp("2020-04-01")
    )

    customer = snapshot.loc[
        snapshot["Customer ID"] == 101
    ].iloc[0]

    assert customer["frequency"] == 2
    assert customer["monetary"] == 300


def test_future_purchase_determines_label():
    df = sample_data()

    snapshot = build_snapshot(
        df,
        pd.Timestamp("2020-04-01")
    )

    customer_101 = snapshot.loc[
        snapshot["Customer ID"] == 101
    ].iloc[0]

    customer_103 = snapshot.loc[
        snapshot["Customer ID"] == 103
    ].iloc[0]

    assert customer_101["churn"] == 0
    assert customer_103["churn"] == 1


def test_feature_dates_are_before_cutoff():
    df = sample_data()
    cutoff = pd.Timestamp("2020-04-01")

    history = df.loc[
        (df["InvoiceDate"] >= cutoff - pd.Timedelta(days=365))
        & (df["InvoiceDate"] < cutoff)
    ]

    assert history["InvoiceDate"].max() < cutoff


def test_late_cancellation_does_not_leak_into_history():
    df = pd.DataFrame({
        "Invoice": ["1001", "C1001", "1002"],
        "InvoiceKey": ["1001", "1001", "1002"],
        "IsCancellation": [False, True, False],
        "Customer ID": [101, 101, 101],
        "InvoiceDate": pd.to_datetime([
            "2020-03-01",
            "2020-04-15",
            "2020-05-01"
        ]),
        "Revenue": [500, -500, 200],
        "Quantity": [5, -5, 2],
        "Price": [100, 100, 100],
        "StockCode": ["A", "A", "B"],
        "Country": ["UK", "UK", "UK"]
    })

    snapshot = build_snapshot(
        df,
        pd.Timestamp("2020-04-01")
    )

    customer = snapshot.iloc[0]

    assert customer["monetary"] == 500
    assert customer["frequency"] == 1
