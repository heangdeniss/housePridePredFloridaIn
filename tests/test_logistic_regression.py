"""Check the saved logistic model's accuracy, precision, recall, F1, and ROC AUC."""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent


def _num(value, pattern):
    match = re.search(pattern, str(value))
    return float(match.group()) if match else np.nan


def load_test_set():
    # Same cleaning / split as the notebook's logistic-regression cells.
    df = pd.read_csv(ROOT / "data" / "redfin_properties_all_cities.csv")
    df = df.dropna(subset=["City", "Price", "Beds", "Baths"])
    df["Price"] = df["Price"].apply(lambda v: float(str(v).replace("$", "").replace(",", "").strip()))
    df["Beds"] = df["Beds"].apply(lambda v: _num(v, r"\d+"))
    df["Baths"] = df["Baths"].apply(lambda v: _num(v, r"\d+\.?\d*"))
    df["Sqft"] = df["Sqft"].apply(lambda v: _num(str(v).replace("sqft", "").replace(",", ""), r"\d+"))
    df = df.dropna(subset=["Price", "Beds", "Baths", "Sqft"])
    for col in ["Price", "Sqft"]:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        df = df[(df[col] >= q1 - 1.5 * iqr) & (df[col] <= q3 + 1.5 * iqr)]
    df = df[(df["Beds"] <= 10) & (df["Baths"] <= 8)]

    threshold = float(df["Price"].median())
    x, y = df[["Beds", "Baths", "Sqft"]], df["Price"]
    x_train, x_test, _, y_test = train_test_split(x, y, test_size=0.20, random_state=168)
    x_train = x_train.dropna(subset=["Beds", "Baths", "Sqft"])
    mean, std = np.mean(x_train, axis=0), np.std(x_train, axis=0)
    return (x_test - mean) / std, y_test, threshold, mean, std


def main():
    x_test, y_test, threshold, mean, std = load_test_set()
    bundle = joblib.load(ROOT / "data" / "logistic_regression_model.joblib")
    assert np.allclose(bundle["mean"].values, mean.values)
    assert np.allclose(bundle["std"].values, std.values)
    assert np.isclose(bundle["threshold"], threshold)

    probabilities = bundle["model"].predict_proba(x_test)[:, 1]
    actual_class = (y_test > threshold).astype(int)
    predicted_class = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(actual_class, predicted_class)
    precision = precision_score(actual_class, predicted_class)
    recall = recall_score(actual_class, predicted_class)
    f1 = f1_score(actual_class, predicted_class)
    roc_auc = roc_auc_score(actual_class, probabilities)
    print(
        f"Logistic regression: accuracy {accuracy:.3f} · precision {precision:.3f} "
        f"· recall {recall:.3f} · F1 {f1:.3f} · ROC AUC {roc_auc:.3f}"
    )

    assert accuracy > 0.65, f"accuracy too low: {accuracy:.3f}"
    assert precision > 0.70, f"above-median precision too low: {precision:.3f}"
    assert roc_auc > 0.75, f"ROC AUC too low: {roc_auc:.3f}"


if __name__ == "__main__":
    main()
