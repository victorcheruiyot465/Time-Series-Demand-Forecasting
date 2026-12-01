from pathlib import Path
import numpy as np
import pandas as pd

def make_demand_series(n_days=1500, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    t = np.arange(n_days)
    weekly = 18 * np.sin(2 * np.pi * t / 7) + 8 * np.cos(2 * np.pi * t / 7)
    annual = 25 * np.sin(2 * np.pi * t / 365.25)
    trend = 0.035 * t
    weekend = np.isin(dates.dayofweek, [5, 6]) * 12
    noise = rng.normal(0, 12, n_days)
    demand = np.maximum(5, 180 + trend + weekly + annual + weekend + noise)
    return pd.DataFrame({"date": dates, "demand": demand.round(2)})

def save_data(output="data/demand.csv", n_days=1500, seed=42):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = make_demand_series(n_days=n_days, seed=seed)
    frame.to_csv(path, index=False)
    return frame
