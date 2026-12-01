import json
from pathlib import Path
import streamlit as st
import pandas as pd
from src.data import save_data
from src.features import make_supervised
from src.modeling import evaluate_forecasts

st.set_page_config(page_title="Demand Forecast Studio",page_icon="⌁",layout="wide")
st.markdown("<style>.stApp{background:#10151d;color:#f2eee2}[data-testid=stSidebar]{background:#171d27}div[data-testid=stMetric]{background:#1b222d;padding:14px;border:1px solid #363c47;border-radius:10px}.stButton>button{background:#d8b75a;color:#15191f;font-weight:700}</style>",unsafe_allow_html=True)
st.title("Demand Forecast Studio")
st.caption("Compare a chronological Random Forest forecast with the weekly seasonal-naive benchmark.")
st.info("Synthetic demand series for demonstrating time-aware validation; not operational company forecasts.")
with st.sidebar:
    st.header("Forecast setup")
    fraction=st.slider("Holdout share",0.10,0.35,0.20,0.05)
    seed=st.number_input("Random seed",0,99999,42)
    run=st.button("Build forecast",use_container_width=True)
if run or "demand_report" not in st.session_state:
    with st.spinner("Generating series and scoring the holdout period..."):
        raw=save_data(seed=int(seed))
        supervised=make_supervised(raw)
        report=evaluate_forecasts(supervised,test_fraction=float(fraction),seed=int(seed))
        scored=pd.read_csv("artifacts/forecast_comparison.csv",parse_dates=["date"])
        st.session_state["demand_report"]=report
        st.session_state["demand_scored"]=scored
report=st.session_state["demand_report"]; scored=st.session_state["demand_scored"]
rf=report["random_forest"]; naive=report["seasonal_naive_7_day"]
a,b,c,d=st.columns(4)
a.metric("Holdout days",f"{report['test_observations']:,}")
b.metric("Forest MAE",f"{rf['mae']:.1f}")
c.metric("Naive MAE",f"{naive['mae']:.1f}")
d.metric("Forest RMSE",f"{rf['rmse']:.1f}")
st.subheader("Actual demand and forecasts")
st.line_chart(scored.set_index("date")[["demand","random_forest_forecast","seasonal_naive_forecast"]])
st.caption(f"Chronological split: {report['train_observations']:,} training rows and {report['test_observations']:,} holdout rows. MAPE excludes zero-demand observations.")
