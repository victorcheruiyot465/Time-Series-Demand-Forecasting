from src.data import make_demand_series
from src.features import make_supervised

def test_features_are_lagged_and_complete():
    raw = make_demand_series(n_days=100, seed=3)
    frame = make_supervised(raw)
    assert len(frame) == 100 - 28
    assert frame[["lag_1", "lag_7", "lag_14", "lag_28"]].notna().all().all()
    assert frame["date"].is_monotonic_increasing
