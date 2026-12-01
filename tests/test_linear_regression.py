"""Check the saved linear model's R² and above-median classification precision."""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, precision_score, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent


def _num(value, pattern):
    match = re.search(pattern, str(value))
    return float(match.group()) if match else np.nan


def load_test_set():
    # Same cleaning / split as the notebook's linear-regression cells.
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

    x, y = df[["Beds", "Baths", "Sqft"]], df["Price"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=168)
    x_train = x_train.dropna(subset=["Beds", "Baths", "Sqft"])
    mean, std = np.mean(x_train, axis=0), np.std(x_train, axis=0)
    return (x_test - mean) / std, y_train, y_test, mean, std


def main():
    x_test, y_train, y_test, mean, std = load_test_set()
    bundle = joblib.load(ROOT / "data" / "linear_regression_model.joblib")
    assert np.allclose(bundle["mean"].values, mean.values)
    assert np.allclose(bundle["std"].values, std.values)

    predicted = bundle["model"].predict(x_test)
    threshold = y_train.median()
    actual_class = (y_test > threshold).astype(int)
    predicted_class = (predicted >= threshold).astype(int)

    r2 = r2_score(y_test, predicted)
    precision = precision_score(actual_class, predicted_class)
    mae = mean_absolute_error(y_test, predicted)
    print(f"Linear regression: R² {r2:.3f} · precision {precision:.3f} · MAE ${mae:,.0f}")

    assert r2 > 0.20, f"R² too low: {r2:.3f}"
    assert precision > 0.65, f"above-median precision too low: {precision:.3f}"
    assert mae < 170_000, f"MAE too high: ${mae:,.0f}"


if __name__ == "__main__":
    main()
