"""
run_project.py
--------------
One-click setup script.  Run this once to:
  1. Install all Python dependencies
  2. Generate synthetic energy data (if not present)
  3. Train the MLP model (if not present)
  4. Launch the Flask web dashboard

Usage:
    python run_project.py
"""

import os
import subprocess
import sys


def step(msg: str):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print('='*60)


def run(cmd: list):
    result = subprocess.run(cmd, check=True)
    return result.returncode == 0


def main():
    python = sys.executable

    # ── Step 1 : Install dependencies ────────────────────────────────────
    step("STEP 1/3 — Installing dependencies from requirements.txt")
    run([python, "-m", "pip", "install", "-r", "requirements.txt", "-q"])
    print("[✓] Dependencies installed.")

    # ── Step 2 : Generate data (if missing) ──────────────────────────────
    data_path = os.path.join("data", "energy.csv")
    if not os.path.exists(data_path):
        step("STEP 2/3 — Generating synthetic energy data")
        run([python, "generate_data.py"])
    else:
        print(f"\n[✓] Data already exists at {data_path} — skipping generation.")

    # ── Step 3 : Train model (if missing) ────────────────────────────────
    model_path = os.path.join("models", "energy_forecast_model.pkl")
    if not os.path.exists(model_path):
        step("STEP 3/3 — Training the MLP Regressor model")
        run([python, "train_model.py"])
    else:
        print(f"[✓] Model already exists at {model_path} — skipping training.")

    # ── Launch Flask ──────────────────────────────────────────────────────
    step("Launching Flask dashboard at http://127.0.0.1:5000")
    print("  Press Ctrl+C to stop the server.\n")
    os.environ["FLASK_DEBUG"] = "false"
    run([python, "app.py"])


if __name__ == "__main__":
    main()
