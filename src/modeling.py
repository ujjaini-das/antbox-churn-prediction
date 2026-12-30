
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.calibration import calibration_curve


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "recency",
    "frequency",
    "monetary",
    "total_quantity",
    "invoice_lines",
    "unique_products",
    "country_count",
    "average_order_value",
    "is_repeat_customer"
]

LOG_FEATURES = [
    "frequency",
    "monetary",
    "total_quantity",
    "invoice_lines",
    "unique_products",
    "country_count",
    "average_order_value"
]


def load_data():
    train = pd.read_csv(
        PROCESSED / "backtest_train.csv"
    )

    test = pd.read_csv(
        PROCESSED / "backtest_test.csv"
    )

    return train, test


def prepare_features(df):
    X = df[FEATURES].copy()

    for column in LOG_FEATURES:
        X[column] = np.log1p(
            X[column].clip(lower=0)
        )

    return X.replace(
        [np.inf, -np.inf],
        np.nan
    )


def calculate_rfm_scores(train, test):
    train_scores = {}
    test_scores = {}

    for column, direction in [
        ("recency", True),
        ("frequency", False),
        ("monetary", False)
    ]:
        reference = train[column].dropna().values

        if direction:
            train_scores[column] = np.searchsorted(
                np.sort(reference),
                train[column],
                side="right"
            ) / len(reference)

            test_scores[column] = np.searchsorted(
                np.sort(reference),
                test[column],
                side="right"
            ) / len(reference)

        else:
            train_scores[column] = 1 - (
                np.searchsorted(
                    np.sort(reference),
                    train[column],
                    side="right"
                ) / len(reference)
            )

            test_scores[column] = 1 - (
                np.searchsorted(
                    np.sort(reference),
                    test[column],
                    side="right"
                ) / len(reference)
            )

    train_probability = (
        0.50 * train_scores["recency"]
        + 0.25 * train_scores["frequency"]
        + 0.25 * train_scores["monetary"]
    )

    test_probability = (
        0.50 * test_scores["recency"]
        + 0.25 * test_scores["frequency"]
        + 0.25 * test_scores["monetary"]
    )

    return (
        np.clip(train_probability, 0.001, 0.999),
        np.clip(test_probability, 0.001, 0.999)
    )


def evaluate_model(name, y_true, probabilities):
    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {
        "model": name,
        "pr_auc": float(
            average_precision_score(
                y_true, probabilities
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true, probabilities
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y_true, probabilities
            )
        ),
        "precision": float(
            precision_score(
                y_true, predictions,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, predictions,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true, predictions,
                zero_division=0
            )
        )
    }


def save_reliability_chart(y_true, baseline, model):
    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    for name, probabilities in [
        ("RFM baseline", baseline),
        ("Logistic Regression", model)
    ]:
        fraction_positive, mean_predicted = calibration_curve(
            y_true,
            probabilities,
            n_bins=10,
            strategy="quantile"
        )

        plt.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=name
        )

    plt.xlabel("Mean predicted churn probability")
    plt.ylabel("Observed churn rate")
    plt.title("Churn Model Reliability Diagram")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUTS / "reliability_chart.png",
        dpi=200
    )

    plt.close()


def main():
    print("Loading backtesting datasets...")

    train, test = load_data()

    X_train = prepare_features(train)
    X_test = prepare_features(test)

    y_train = train["churn"].astype(int)
    y_test = test["churn"].astype(int)

    print("Training rows:", len(train))
    print("Testing rows:", len(test))

    print("Calculating RFM baseline...")

    _, rfm_test = calculate_rfm_scores(
        X_train,
        X_test
    )

    print("Training Logistic Regression...")

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    model_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    print("Evaluating models...")

    results = [
        evaluate_model(
            "RFM Baseline",
            y_test,
            rfm_test
        ),
        evaluate_model(
            "Logistic Regression",
            y_test,
            model_probabilities
        )
    ]

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        OUTPUTS / "model_comparison.csv",
        index=False
    )

    with open(
        OUTPUTS / "model_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            results,
            file,
            indent=4
        )

    predictions = test[
        ["Customer ID", "cutoff_date", "churn"]
    ].copy()

    predictions["rfm_churn_probability"] = rfm_test

    predictions["predicted_churn_probability"] = (
        model_probabilities
    )

    predictions["predicted_churn"] = (
        model_probabilities >= 0.5
    ).astype(int)

    predictions.to_csv(
        OUTPUTS / "churn_predictions.csv",
        index=False
    )

    coefficients = pd.DataFrame({
        "feature": FEATURES,
        "coefficient": model.named_steps[
            "classifier"
        ].coef_[0]
    })

    coefficients["absolute_coefficient"] = (
        coefficients["coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    coefficients.to_csv(
        OUTPUTS / "feature_importance.csv",
        index=False
    )

    save_reliability_chart(
        y_test,
        rfm_test,
        model_probabilities
    )

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nMODEL TRAINING COMPLETE")

    print("Saved:")
    print("outputs/model_comparison.csv")
    print("outputs/model_metrics.json")
    print("outputs/churn_predictions.csv")
    print("outputs/feature_importance.csv")
    print("outputs/reliability_chart.png")


if __name__ == "__main__":
    main()
