# Time Series Demand Forecasting and Predictive Analytics

A self-contained forecasting project covering synthetic demand generation, time-aware validation, baseline comparison, and forecast visualization.

> **Portfolio/demo note:** the included demand series is synthetic and designed to illustrate a workflow. It is not historical company data or evidence of achieved forecasting accuracy.

## Goals
- Explore trend, weekly seasonality, and calendar effects.
- Establish a seasonal-naive benchmark.
- Compare a lag-feature Random Forest with the benchmark.
- Use chronological train/test separation to avoid future-to-past leakage.
- Report MAE, RMSE, and MAPE, with a caveat for zero-demand periods.

## Run
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m src.run
```

Outputs are saved to `artifacts/`.

## Structure
```text
src/data.py       # synthetic daily demand series
src/features.py   # lag and calendar feature construction
src/modeling.py   # chronological evaluation and plots
src/run.py        # end-to-end workflow
tests/            # data and feature checks
```

## Workflow
1. Generate daily demand with trend, weekly seasonality, annual seasonality, and noise.
2. Build lagged demand and calendar features.
3. Reserve the final 20% of observations as a chronological test set.
4. Compare a weekly seasonal-naive forecast against a Random Forest regressor.
5. Report MAE and RMSE; MAPE is computed only where actual demand is non-zero.
6. Plot actual and predicted demand over the holdout period.

## Important forecasting caveats
- Random train/test splitting is inappropriate for this time series.
- A real deployment should use rolling-origin backtesting and compare multiple forecast horizons.
- External drivers (promotions, holidays, price, stock-outs, weather) should be included only when available at forecast time.
- Prediction intervals and forecast reconciliation may be needed for operational planning.


## Interactive dashboard

Start the local dashboard with `streamlit run app.py` after installing `requirements.txt`. The dashboard uses the existing project workflow and clearly labels sample data and model limitations.
