"""Export the trained weights and price statistics for the browser frontend."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FRONTEND_DIR = ROOT / "frontend"


def _clean_price(p):
    if pd.isna(p):
        return np.nan
    try:
        return float(str(p).replace("$", "").replace(",", "").strip())
    except ValueError:
        return np.nan


def _clean_num(v):
    if pd.isna(v):
        return np.nan
    m = re.search(r"\d+\.?\d*", str(v))
    return float(m.group()) if m else np.nan


def main():
    model = joblib.load(DATA_DIR / "housePridePredFlorida.joblib")
    stats = joblib.load(DATA_DIR / "training_stats.joblib")
    logistic = joblib.load(DATA_DIR / "logistic_regression_model.joblib")

    # Same cleaning / IQR filtering as nn_app.py's load_model().
    df = pd.read_csv(DATA_DIR / "redfin_properties_all_cities.csv")
    df["Price"] = df["Price"].apply(_clean_price)
    df["Beds"] = df["Beds"].apply(_clean_num)
    df["Baths"] = df["Baths"].apply(_clean_num)
    df["Sqft"] = df["Sqft"].apply(_clean_num)
    df.dropna(subset=["Price", "Beds", "Baths", "Sqft"], inplace=True)
    for col in ["Price", "Sqft"]:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        df = df[(df[col] >= q1 - 1.5 * iqr) & (df[col] <= q3 + 1.5 * iqr)]
    df = df[(df["Beds"] <= 10) & (df["Baths"] <= 8)]

    prices = df["Price"].values
    threshold = float(np.median(prices))
    above = prices[prices > threshold]
    below = prices[prices <= threshold]

    def np_list(t):
        return np.asarray(t.detach() if hasattr(t, "detach") else t).tolist()

    data = {
        "weights": {key: np_list(value) for key, value in model.items()},
        "mean": stats["mean"].tolist(),
        "std": stats["std"].tolist(),
        "price_threshold": threshold,
        "mean_above": float(above.mean()),
        "mean_below": float(below.mean()),
        "std_above": float(above.std()),
        "std_below": float(below.std()),
        "logistic": {
            "coefficients": logistic["model"].coef_[0].tolist(),
            "intercept": float(logistic["model"].intercept_[0]),
            "mean": logistic["mean"].tolist(),
            "std": logistic["std"].tolist(),
            "threshold": float(logistic["threshold"]),
            "mean_above": logistic["mean_above"],
            "mean_below": logistic["mean_below"],
            "std_above": logistic["std_above"],
            "std_below": logistic["std_below"],
        },
    }
    out = FRONTEND_DIR / "model-data.js"
    out.write_text("window.MODEL_DATA = " + json.dumps(data, indent=2) + ";\n")
    print(f"Wrote {out} ({len(prices)} listings)")


if __name__ == "__main__":
    main()
