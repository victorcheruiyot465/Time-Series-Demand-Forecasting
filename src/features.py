import pandas as pd

def make_supervised(frame, lags=(1, 7, 14, 28)):
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)
    for lag in lags:
        data[f"lag_{lag}"] = data["demand"].shift(lag)
    data["rolling_mean_7"] = data["demand"].shift(1).rolling(7).mean()
    data["day_of_week"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month
    data["day_of_year"] = data["date"].dt.dayofyear
    return data.dropna().reset_index(drop=True)
