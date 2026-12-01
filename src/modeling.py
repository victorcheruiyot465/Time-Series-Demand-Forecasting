from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

def evaluate_forecasts(frame, output_dir="artifacts", test_fraction=.20, seed=42):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = frame.sort_values("date").reset_index(drop=True)
    split = int(len(data) * (1 - test_fraction))
    train, test = data.iloc[:split], data.iloc[split:]
    features = [c for c in data.columns if c not in ("date", "demand")]
    model = RandomForestRegressor(n_estimators=350, min_samples_leaf=3,
                                  random_state=seed, n_jobs=-1)
    model.fit(train[features], train["demand"])
    pred = model.predict(test[features])
    seasonal_naive = test["lag_7"].to_numpy()

    def metrics(actual, forecast):
        actual = np.asarray(actual)
        forecast = np.asarray(forecast)
        nonzero = actual != 0
        return {
            "mae": float(mean_absolute_error(actual, forecast)),
            "rmse": float(np.sqrt(mean_squared_error(actual, forecast))),
            "mape_percent_nonzero_only": float(
                np.mean(np.abs((actual[nonzero] - forecast[nonzero]) /
                               actual[nonzero])) * 100
            ) if nonzero.any() else None
        }

    report = {
        "train_observations": len(train),
        "test_observations": len(test),
        "random_forest": metrics(test["demand"], pred),
        "seasonal_naive_7_day": metrics(test["demand"], seasonal_naive)
    }
    with (out / "metrics.json").open("w") as f:
        json.dump(report, f, indent=2)

    scored = test[["date", "demand"]].copy()
    scored["random_forest_forecast"] = pred
    scored["seasonal_naive_forecast"] = seasonal_naive
    scored.to_csv(out / "forecast_comparison.csv", index=False)

    plt.figure(figsize=(11, 5))
    plt.plot(test["date"], test["demand"], label="Actual")
    plt.plot(test["date"], pred, label="Random Forest")
    plt.plot(test["date"], seasonal_naive, label="Seasonal naive", alpha=.8)
    plt.xlabel("Date")
    plt.ylabel("Demand")
    plt.title("Demand forecast — chronological holdout")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "forecast.png", dpi=160)
    plt.close()
    return report
