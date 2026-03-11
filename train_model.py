"""
train_model.py
--------------
Loads (or generates) the energy dataset, engineers features, trains an MLP
Regressor, evaluates it, and saves the model + scaler artefacts to disk.

Usage:
    python train_model.py
"""

import os
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – safe on all machines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── paths ────────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join("data", "energy.csv")
MODEL_DIR  = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "energy_forecast_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "features.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("data",    exist_ok=True)

# ── 1. Load / generate data ───────────────────────────────────────────────────
def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_PATH):
        print("[!] energy.csv not found – generating synthetic data …")
        from generate_data import generate_energy_data
        df = generate_energy_data()
        df.to_csv(DATA_PATH)
        print(f"[✓] Synthetic data saved to {DATA_PATH}")
    else:
        print(f"[✓] Loading data from {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, parse_dates=["Datetime"], index_col="Datetime")
    df = df.resample("h").mean()
    df = df.ffill()
    return df


# ── 2. Feature engineering ────────────────────────────────────────────────────
FEATURE_COLS = ["hour", "day_of_week", "month", "is_weekend", "hour_sin", "hour_cos"]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"]        = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"]       = df.index.month
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
    # Cyclical encoding of hour so the model understands 23 → 0 continuity
    df["hour_sin"]    = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]    = np.cos(2 * np.pi * df["hour"] / 24)
    return df


# ── 3. Train ──────────────────────────────────────────────────────────────────
def train(df: pd.DataFrame):
    df = add_features(df)

    X = df[FEATURE_COLS].values
    y = df["Energy"].values

    # Chronological split (80 / 20) – no shuffle to avoid data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print("\n[…] Training MLP Regressor …")
    model = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        verbose=False,
    )
    model.fit(X_train_s, y_train)

    # ── 4. Evaluate ───────────────────────────────────────────────────────────
    predictions = model.predict(X_test_s)
    mae  = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2   = r2_score(y_test, predictions)

    print("\n╔══════════════════════════════════════╗")
    print("║        Model Evaluation Results      ║")
    print("╠══════════════════════════════════════╣")
    print(f"║  MAE  (Mean Absolute Error) : {mae:>7.2f} ║")
    print(f"║  RMSE (Root Mean Sq Error)  : {rmse:>7.2f} ║")
    print(f"║  R²   Score                 : {r2:>7.4f} ║")
    print("╚══════════════════════════════════════╝")

    # ── 5. Plots ──────────────────────────────────────────────────────────────
    _plot_trend(df)
    _plot_predictions(y_test, predictions)
    _plot_hourly_avg(df)

    # ── 6. Save artefacts ─────────────────────────────────────────────────────
    joblib.dump(model,        MODEL_PATH)
    joblib.dump(scaler,       SCALER_PATH)
    joblib.dump(FEATURE_COLS, FEATURES_PATH)

    print(f"\n[✓] Model  saved → {MODEL_PATH}")
    print(f"[✓] Scaler saved → {SCALER_PATH}")
    print("[✓] Training complete!\n")
    return model, scaler


# ── Helper plots ──────────────────────────────────────────────────────────────
def _plot_trend(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(df.index, df["Energy"], linewidth=0.6, color="#2196F3", alpha=0.8)
    ax.set_title("Energy Consumption Over Time", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Energy (kWh)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join("data", "energy_trend.png"), dpi=150)
    plt.close(fig)
    print("[✓] Trend plot saved → data/energy_trend.png")


def _plot_predictions(y_true, y_pred, n: int = 300):
    fig, ax = plt.subplots(figsize=(15, 4))
    ax.plot(y_true[:n], label="Actual",    color="#2196F3", alpha=0.85, linewidth=1.2)
    ax.plot(y_pred[:n], label="Predicted", color="#FF5722", alpha=0.85, linewidth=1.2, linestyle="--")
    ax.set_title(f"Actual vs Predicted Energy (first {n} test samples)", fontsize=14)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Energy (kWh)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join("data", "predictions.png"), dpi=150)
    plt.close(fig)
    print("[✓] Prediction comparison plot saved → data/predictions.png")


def _plot_hourly_avg(df: pd.DataFrame):
    hourly = df.groupby("hour")["Energy"].mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(hourly.index, hourly.values, color="#4CAF50", edgecolor="white", linewidth=0.5)
    ax.set_title("Average Energy Consumption by Hour of Day", fontsize=14)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Avg Energy (kWh)")
    ax.set_xticks(range(24))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join("data", "hourly_avg.png"), dpi=150)
    plt.close(fig)
    print("[✓] Hourly average plot saved → data/hourly_avg.png")


if __name__ == "__main__":
    data = load_data()
    train(data)
