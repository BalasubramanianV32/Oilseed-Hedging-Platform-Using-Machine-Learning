"""
hedge_strategy.py
-----------------
Implements a basic commodity hedging strategy using Linear Regression.

What is hedging?
  A hedge protects a trader from price risk.  If you HOLD a commodity
  (spot position), you can SELL futures contracts to offset potential losses.

This module:
  1. Loads spot and futures price CSVs
  2. Calculates price changes (returns)
  3. Fits a Linear Regression: Δspot ~ β × Δfutures
     β  is the Hedge Ratio (how many futures units per spot unit)
  4. Computes Variance Reduction %
  5. Saves the hedge-ratio model for use in Flask
  6. Returns a recommended futures lot size

MCX lot sizes (approximate) used for recommendation:
  Groundnut  : 10 MT = 10,000 kg
  Mustard    : 10 MT
  Soybean    : 10 MT
  Sunflower  : 10 MT
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(__file__)
SPOT_PATH     = os.path.join(BASE_DIR, "data", "spot_prices.csv")
FUTURES_PATH  = os.path.join(BASE_DIR, "data", "futures_prices.csv")
HEDGE_MODEL_P = os.path.join(BASE_DIR, "models", "hedge_ratio_model.pkl")

# MCX standard lot sizes in kg
LOT_SIZES = {
    "Groundnut": 10000,
    "Mustard"  : 10000,
    "Soybean"  : 10000,
    "Sunflower": 10000,
}


def compute_hedge_ratio(spot_path: str = SPOT_PATH,
                        futures_path: str = FUTURES_PATH,
                        commodity: str = "Groundnut") -> dict:
    """
    Compute the Optimal Hedge Ratio using OLS Linear Regression.

    The formula is:
        h* = Cov(ΔS, ΔF) / Var(ΔF)

    Using LinearRegression gives the same h* as the formula above.

    Returns a dict with:
        hedge_ratio        : float
        variance_reduction : float (percentage)
        model              : fitted LinearRegression
    """
    # ── Load data ─────────────────────────────────────────────────────────────
    spot_df    = pd.read_csv(spot_path,    parse_dates=["Date"])
    futures_df = pd.read_csv(futures_path, parse_dates=["Date"])

    # Merge on Date
    df = pd.merge(spot_df, futures_df, on="Date", how="inner")
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── Compute daily price changes ───────────────────────────────────────────
    df["dSpot"]    = df["SpotPrice"].diff()
    df["dFutures"] = df["FuturesPrice"].diff()
    df.dropna(inplace=True)

    dS = df["dSpot"].values.reshape(-1, 1)     # dependent variable
    dF = df["dFutures"].values.reshape(-1, 1)  # independent variable

    # ── Fit OLS regression  ΔS = h* × ΔF + ε ────────────────────────────────
    model = LinearRegression(fit_intercept=True)
    model.fit(dF, dS)

    hedge_ratio = float(model.coef_[0][0])

    # ── Variance of unhedged position ─────────────────────────────────────────
    var_spot = float(np.var(df["dSpot"]))

    # ── Variance of hedged position  Var(ΔS - h*×ΔF) ────────────────────────
    hedged_position = df["dSpot"].values - hedge_ratio * df["dFutures"].values
    var_hedged      = float(np.var(hedged_position))

    # ── Variance reduction % ──────────────────────────────────────────────────
    if var_spot > 0:
        variance_reduction = max(0.0, (1 - var_hedged / var_spot) * 100)
    else:
        variance_reduction = 0.0

    # ── Save model ────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(HEDGE_MODEL_P), exist_ok=True)
    joblib.dump(model, HEDGE_MODEL_P)
    print(f"[Hedge] Hedge ratio model saved to: {HEDGE_MODEL_P}")
    print(f"[Hedge] Hedge Ratio          : {hedge_ratio:.4f}")
    print(f"[Hedge] Variance Reduction % : {variance_reduction:.2f}%")

    return {
        "hedge_ratio"        : round(hedge_ratio, 4),
        "variance_reduction" : round(variance_reduction, 2),
        "model"              : model,
    }


def recommend_futures_lots(predicted_price: float,
                           hedge_ratio: float,
                           exposure_kg: float = 10000,
                           commodity: str = "Groundnut") -> int:
    """
    Given a predicted spot price and hedge ratio, compute how many
    futures LOTS a trader should sell to hedge their physical exposure.

    Formula:
        Lots = (hedge_ratio × exposure_kg) / lot_size

    Parameters
    ----------
    predicted_price : float  – predicted next-day spot price (₹ per quintal)
    hedge_ratio     : float  – OLS hedge ratio
    exposure_kg     : float  – physical commodity owned (kg), default 10,000 kg (1 MT)
    commodity       : str    – commodity name

    Returns
    -------
    int : recommended number of futures lots to sell
    """
    lot_size = LOT_SIZES.get(commodity, 10000)
    lots = (hedge_ratio * exposure_kg) / lot_size
    return max(1, round(lots))


# ── Standalone test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = compute_hedge_ratio()
    lots   = recommend_futures_lots(
        predicted_price=5950.0,
        hedge_ratio=result["hedge_ratio"]
    )
    print(f"\nRecommended futures lots to sell: {lots}")
