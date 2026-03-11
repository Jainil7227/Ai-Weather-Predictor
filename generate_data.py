"""
generate_data.py
----------------
Generates synthetic hourly energy consumption data that simulates a real-world
commercial building with realistic daily, weekly, and seasonal patterns.
"""

import os
import pandas as pd
import numpy as np


def generate_energy_data(start: str = "2023-01-01", periods: int = 17520) -> pd.DataFrame:
    """
    Generate synthetic hourly energy consumption data.

    Parameters
    ----------
    start   : Start date string (YYYY-MM-DD)
    periods : Number of hourly records to generate (default = 2 years)

    Returns
    -------
    pd.DataFrame with a DatetimeIndex and a single 'Energy' column (kWh)
    """
    np.random.seed(42)

    date_range = pd.date_range(start=start, periods=periods, freq="h")

    # Hourly usage profile for a commercial/mixed-use building (multiplier)
    HOUR_PROFILE = {
        0: 0.38, 1: 0.33, 2: 0.30, 3: 0.29, 4: 0.32, 5: 0.48,
        6: 0.68, 7: 0.88, 8: 1.00, 9: 1.10, 10: 1.18, 11: 1.20,
        12: 1.12, 13: 1.10, 14: 1.18, 15: 1.20, 16: 1.10, 17: 1.02,
        18: 0.92, 19: 0.85, 20: 0.78, 21: 0.68, 22: 0.58, 23: 0.48,
    }

    energy_values = []
    for dt in date_range:
        base = 260.0  # baseline kWh

        # Time-of-day factor
        hour_factor = HOUR_PROFILE[dt.hour]

        # Day-of-week: weekends ~55 % of weekday load
        day_factor = 0.55 if dt.dayofweek >= 5 else 1.0

        # Seasonal factor: higher in summer (cooling) and winter (heating)
        month = dt.month
        if month in (12, 1, 2):        # Winter
            season_factor = 1.22
        elif month in (3, 4, 5):       # Spring
            season_factor = 0.95
        elif month in (6, 7, 8):       # Summer
            season_factor = 1.30
        else:                          # Autumn
            season_factor = 1.05

        value = base * hour_factor * day_factor * season_factor
        # Add ±10 % Gaussian noise
        noise = np.random.normal(0, value * 0.10)
        energy_values.append(max(5.0, value + noise))

    df = pd.DataFrame({"Energy": energy_values}, index=date_range)
    df.index.name = "Datetime"
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_energy_data()
    out_path = os.path.join("data", "energy.csv")
    df.to_csv(out_path)
    print(f"[✓] Generated {len(df):,} hourly records → {out_path}")
    print(df["Energy"].describe().round(2).to_string())
