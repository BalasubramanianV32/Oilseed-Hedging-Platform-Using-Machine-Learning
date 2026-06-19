"""
train_model.py
--------------
Trains a Linear Regression model to predict next-day oilseed closing prices.

Steps:
  1. Preprocess data (via preprocessing.py)
  2. Train Linear Regression
  3. Evaluate with MAE, RMSE, R² Score
  4. Save model with Joblib
  5. Generate three graphs:
       a) Actual vs Predicted Price
       b) Residual Error Plot
       c) Correlation Heatmap

Run this script BEFORE starting the Flask app:
    python train_model.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocessing import load_and_preprocess

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(__file__)
MODEL_PATH  = os.path.join(BASE_DIR, "models", "linear_regression_model.pkl")
GRAPHS_DIR  = os.path.join(BASE_DIR, "graphs")
os.makedirs(GRAPHS_DIR, exist_ok=True)


# ════════════════════════════════════════════════════════════════════════════
# 1. LOAD & PREPROCESS DATA
# ════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  Oilseed Price Prediction — Model Training")
print("=" * 60)

X_train, X_test, y_train, y_test, scaler, feature_cols, df = load_and_preprocess()


# ════════════════════════════════════════════════════════════════════════════
# 2. TRAIN LINEAR REGRESSION MODEL
# ════════════════════════════════════════════════════════════════════════════
print("\n[Training] Fitting Linear Regression ...")
model = LinearRegression()
model.fit(X_train, y_train)

# Save the trained model
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f"[Training] Model saved to: {MODEL_PATH}")


# ════════════════════════════════════════════════════════════════════════════
# 3. EVALUATE MODEL
# ════════════════════════════════════════════════════════════════════════════
y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n" + "-" * 40)
print("  Model Evaluation on Test Set")
print("-" * 40)
print(f"  MAE   (Mean Absolute Error)  : Rs. {mae:.2f}")
print(f"  RMSE  (Root Mean Sq. Error)  : Rs. {rmse:.2f}")
print(f"  R²    (Coefficient of Det.)  : {r2:.4f}")
print("-" * 40)


# ════════════════════════════════════════════════════════════════════════════
# 4. GENERATE GRAPHS
# ════════════════════════════════════════════════════════════════════════════

# ── Colour palette ─────────────────────────────────────────────────────────
DARK_BG  = "#1a1a2e"
CARD_BG  = "#16213e"
ACCENT1  = "#e94560"    # coral-red  → actual prices
ACCENT2  = "#0f3460"    # deep-blue  → predicted prices line fill
LINE2    = "#53d8fb"    # cyan       → predicted prices line
NEUTRAL  = "#a8b2d8"
GRID_COL = "#2a2a4a"


def apply_dark_theme(ax, fig):
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=NEUTRAL, labelsize=9)
    ax.xaxis.label.set_color(NEUTRAL)
    ax.yaxis.label.set_color(NEUTRAL)
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COL)
    ax.grid(color=GRID_COL, linestyle="--", linewidth=0.5, alpha=0.7)


# ── 4a. Actual vs Predicted Price ──────────────────────────────────────────
print("\n[Graphs] Generating Actual vs Predicted Price plot ...")
fig, ax = plt.subplots(figsize=(12, 5))
apply_dark_theme(ax, fig)

indices = np.arange(len(y_test))
ax.plot(indices, y_test,  color=ACCENT1, linewidth=1.4, label="Actual Price",    alpha=0.9)
ax.plot(indices, y_pred,  color=LINE2,   linewidth=1.4, label="Predicted Price", alpha=0.9, linestyle="--")
ax.fill_between(indices, y_test, y_pred, alpha=0.08, color=LINE2)

ax.set_title("Oilseed Close Price — Actual vs Predicted", fontsize=14, fontweight="bold", pad=14)
ax.set_xlabel("Test Sample Index")
ax.set_ylabel("Price (₹ / Quintal)")
legend = ax.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=NEUTRAL, fontsize=9)

# Annotation box with metrics
metrics_text = f"MAE  : Rs.{mae:.1f}\nRMSE : Rs.{rmse:.1f}\nR²   : {r2:.4f}"
ax.text(0.98, 0.05, metrics_text, transform=ax.transAxes,
        fontsize=8.5, verticalalignment="bottom", horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=DARK_BG, edgecolor=ACCENT1, alpha=0.8),
        color=NEUTRAL, fontfamily="monospace")

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "actual_vs_predicted.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved -> graphs/actual_vs_predicted.png")


# ── 4b. Residual Error Plot ────────────────────────────────────────────────
print("[Graphs] Generating Residual Error plot ...")
residuals = y_test - y_pred

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor(DARK_BG)

# Left: Residuals over index
ax1 = axes[0]
apply_dark_theme(ax1, fig)
ax1.scatter(np.arange(len(residuals)), residuals,
            color=ACCENT1, alpha=0.5, s=12, edgecolors="none")
ax1.axhline(0, color=LINE2, linewidth=1.2, linestyle="--")
ax1.set_title("Residuals vs Index", fontsize=12, fontweight="bold", pad=12)
ax1.set_xlabel("Test Sample Index")
ax1.set_ylabel("Residual (Actual − Predicted)")

# Right: Residual histogram
ax2 = axes[1]
apply_dark_theme(ax2, fig)
ax2.hist(residuals, bins=35, color=ACCENT1, edgecolor=DARK_BG, alpha=0.85)
ax2.axvline(0, color=LINE2, linewidth=1.5, linestyle="--", label="Zero error")
ax2.set_title("Residual Distribution", fontsize=12, fontweight="bold", pad=12)
ax2.set_xlabel("Residual Value")
ax2.set_ylabel("Frequency")
ax2.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=NEUTRAL, fontsize=9)

fig.suptitle("Residual Error Analysis", color="white", fontsize=14,
             fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "residual_error.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved -> graphs/residual_error.png")


# ── 4c. Correlation Heatmap ────────────────────────────────────────────────
print("[Graphs] Generating Correlation Heatmap ...")

# Use the full processed dataframe (with lag features)
heatmap_cols = ["Open", "High", "Low", "Close", "Volume",
                "SeasonalIndex", "CrudeOil",
                "Close_lag1", "Close_lag5", "Close_lag10"]
corr_matrix = df[heatmap_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(DARK_BG)

n = len(heatmap_cols)
# Custom red-dark-blue diverging colourmap
cmap = plt.get_cmap("coolwarm")
im = ax.imshow(corr_matrix.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

# Colorbar
cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
cbar.ax.yaxis.set_tick_params(color=NEUTRAL, labelsize=8)
cbar.outline.set_edgecolor(GRID_COL)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=NEUTRAL)

# Axis labels
ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(heatmap_cols, rotation=45, ha="right", fontsize=8.5, color=NEUTRAL)
ax.set_yticklabels(heatmap_cols, fontsize=8.5, color=NEUTRAL)

# Cell annotations
for i in range(n):
    for j in range(n):
        val = corr_matrix.values[i, j]
        text_col = "white" if abs(val) > 0.5 else NEUTRAL
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=7.5, color=text_col)

ax.set_title("Feature Correlation Heatmap", color="white",
             fontsize=14, fontweight="bold", pad=16)

for spine in ax.spines.values():
    spine.set_edgecolor(GRID_COL)

plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved -> graphs/correlation_heatmap.png")


# ════════════════════════════════════════════════════════════════════════════
# 5. TRAIN HEDGE MODEL
# ════════════════════════════════════════════════════════════════════════════
print("\n[Hedge] Training hedge ratio model ...")
from hedge_strategy import compute_hedge_ratio
hedge_result = compute_hedge_ratio()

print("\n" + "=" * 60)
print("  Training Complete!")
print("=" * 60)
print(f"  Hedge Ratio           : {hedge_result['hedge_ratio']}")
print(f"  Variance Reduction    : {hedge_result['variance_reduction']} %")
print("\n  Files saved:")
print(f"    models/linear_regression_model.pkl")
print(f"    models/scaler.pkl")
print(f"    models/hedge_ratio_model.pkl")
print(f"    graphs/actual_vs_predicted.png")
print(f"    graphs/residual_error.png")
print(f"    graphs/correlation_heatmap.png")
print("\n  ✅ You can now start the Flask app:  python app.py")
