"""
Data Generator for Oilseed Price Prediction Project
Generates realistic synthetic CSV files simulating MCX/NCDEX oilseed prices
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

def generate_oilseed_prices(commodity, base_price, n_days=500):
    """Generate realistic OHLCV data for a commodity"""
    dates = [datetime(2022, 1, 1) + timedelta(days=i) for i in range(n_days)]
    # Filter out Sundays (Indian markets closed)
    dates = [d for d in dates if d.weekday() != 6][:n_days]

    prices = [base_price]
    for _ in range(len(dates) - 1):
        change = np.random.normal(0, base_price * 0.012)
        # Add slight upward trend
        trend = base_price * 0.0003
        new_price = max(prices[-1] + change + trend, base_price * 0.5)
        prices.append(new_price)

    data = []
    for i, (date, close) in enumerate(zip(dates, prices)):
        daily_range = close * np.random.uniform(0.005, 0.025)
        open_p  = close + np.random.normal(0, daily_range * 0.3)
        high    = max(open_p, close) + abs(np.random.normal(0, daily_range * 0.5))
        low     = min(open_p, close) - abs(np.random.normal(0, daily_range * 0.5))
        volume  = int(np.random.uniform(5000, 50000))
        oi      = int(np.random.uniform(10000, 100000))
        # Seasonal index (1=Jan peak for oilseeds, simulated)
        month = date.month
        seasonal = 1.0 + 0.08 * np.sin(2 * np.pi * (month - 3) / 12)
        crude   = 75 + np.random.normal(0, 5) + i * 0.01
        data.append({
            "Date": date.strftime("%Y-%m-%d"),
            "Open": round(open_p, 2),
            "High": round(high, 2),
            "Low": round(low, 2),
            "Close": round(close, 2),
            "Volume": volume,
            "OpenInterest": oi,
            "SeasonalIndex": round(seasonal, 4),
            "CrudeOil": round(crude, 2)
        })

    return pd.DataFrame(data)


def generate_spot_futures(base_spot, n_days=500):
    """Generate spot and futures price datasets for hedging module"""
    dates = [datetime(2022, 1, 1) + timedelta(days=i) for i in range(n_days)]
    dates = [d for d in dates if d.weekday() != 6][:n_days]

    spot_prices, futures_prices = [base_spot], [base_spot * 1.02]
    for _ in range(len(dates) - 1):
        s_change = np.random.normal(0, base_spot * 0.011)
        f_change = np.random.normal(0, base_spot * 0.013)
        new_spot = max(spot_prices[-1] + s_change, base_spot * 0.5)
        new_fut  = max(futures_prices[-1] + f_change, base_spot * 0.5)
        spot_prices.append(new_spot)
        futures_prices.append(new_fut)

    spot_df = pd.DataFrame({
        "Date": [d.strftime("%Y-%m-%d") for d in dates],
        "SpotPrice": [round(p, 2) for p in spot_prices]
    })
    futures_df = pd.DataFrame({
        "Date": [d.strftime("%Y-%m-%d") for d in dates],
        "FuturesPrice": [round(p, 2) for p in futures_prices]
    })
    return spot_df, futures_df


# ── Generate main dataset (Groundnut as default commodity) ──────────────────
print("Generating oilseed_prices.csv  (Groundnut, base ₹5800) ...")
df_main = generate_oilseed_prices("Groundnut", base_price=5800)
df_main.to_csv("/home/claude/OilseedPricePrediction/data/oilseed_prices.csv", index=False)

# ── Generate spot & futures ──────────────────────────────────────────────────
print("Generating spot_prices.csv and futures_prices.csv ...")
spot_df, futures_df = generate_spot_futures(base_spot=5800)
spot_df.to_csv("/home/claude/OilseedPricePrediction/data/spot_prices.csv", index=False)
futures_df.to_csv("/home/claude/OilseedPricePrediction/data/futures_prices.csv", index=False)

print("✅ All CSV files generated successfully!")
print(f"   oilseed_prices.csv  : {len(df_main)} rows")
print(f"   spot_prices.csv     : {len(spot_df)} rows")
print(f"   futures_prices.csv  : {len(futures_df)} rows")
