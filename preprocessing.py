"""
preprocessing.py
----------------
Handles all data preprocessing steps for the Oilseed Price Prediction project.
Steps:
  1. Load CSV data
  2. Handle missing values (forward fill)
  3. Convert columns to numeric
  4. Engineer lag features  (Close_lag1, Close_lag5, Close_lag10)
  5. Normalise with MinMaxScaler
  6. Split into train / test sets (80 / 20)

Beginners: Run this file standalone to check that preprocessing works.
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), "data", "oilseed_prices.csv")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "models", "scaler.pkl")


def load_and_preprocess(csv_path: str = DATA_PATH):
    """
    Load the CSV, clean it, add lag features and return X, y, and the scaler.

    Returns
    -------
    X_train, X_test, y_train, y_test : numpy arrays
    scaler                            : fitted MinMaxScaler (saved to disk)
    feature_cols                      : list of feature column names
    """
    # ── 1. Load data ─────────────────────────────────────────────────────────
    print(f"[Preprocessing] Loading data from: {csv_path}")
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── 2. Convert all relevant columns to numeric (coerce bad values → NaN) ─
    num_cols = ["Open", "High", "Low", "Close", "Volume",
                "OpenInterest", "SeasonalIndex", "CrudeOil"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── 3. Handle missing values with forward fill, then backward fill ────────
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    # ── 4. Feature engineering: lag features ─────────────────────────────────
    df["Close_lag1"]  = df["Close"].shift(1)   # price 1 day ago
    df["Close_lag5"]  = df["Close"].shift(5)   # price 5 days ago
    df["Close_lag10"] = df["Close"].shift(10)  # price 10 days ago

    # Drop rows that now have NaN due to lagging
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── 5. Define features (X) and target (y) ────────────────────────────────
    feature_cols = ["Open", "High", "Low", "Volume", "OpenInterest",
                    "SeasonalIndex", "CrudeOil",
                    "Close_lag1", "Close_lag5", "Close_lag10"]
    target_col   = "Close"

    X = df[feature_cols].values
    y = df[target_col].values

    # ── 6. Normalise features using MinMaxScaler ──────────────────────────────
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Save scaler so Flask app can reuse it for new inputs
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[Preprocessing] Scaler saved to: {SCALER_PATH}")

    # ── 7. Train / test split (80 / 20) ──────────────────────────────────────
    split = int(len(X_scaled) * 0.8)
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train, y_test = y[:split],         y[split:]

    print(f"[Preprocessing] Total rows   : {len(df)}")
    print(f"[Preprocessing] Training rows: {len(X_train)}")
    print(f"[Preprocessing] Testing  rows: {len(X_test)}")

    return X_train, X_test, y_train, y_test, scaler, feature_cols, df


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler, feature_cols, df = load_and_preprocess()
    print("\nFeature columns:", feature_cols)
    print("X_train shape  :", X_train.shape)
    print("y_train shape  :", y_train.shape)
    print("First 3 target values:", y_train[:3])
