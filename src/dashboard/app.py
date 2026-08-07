"""
Tata Steel Failure Prediction — Streamlit Dashboard

Run with:
    streamlit run src/dashboard/app.py

Layout:
    Sidebar  : simulation controls + manual predict form
    Main     : live metrics → gauge + latest reading → sensor trends
               → failure timeline → mode breakdown → alert table
"""

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).parent.parent.parent))

from src.dashboard.alerts import failure_summary, get_alerts
from src.dashboard.charts import (
    failure_mode_bar,
    probability_gauge,
    probability_timeline,
    sensor_trend,
)
from src.dashboard.components import (
    latest_reading_box,
    manual_predict_form,
    metric_row,
    sidebar_controls,
)
from src.data.simulator import SteelPlantSimulator
from src.models.predict import FailurePredictor

# -----------------------------------------------------------------------
# Page config
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="Tata Steel — Failure Prediction",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    .stMetric { background: #1E293B; border-radius: 8px; padding: 12px; }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------
# Cached resource loaders — load once, reuse across reruns
# -----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ML models...")
def load_predictor() -> FailurePredictor:
    return FailurePredictor()


# -----------------------------------------------------------------------
# Session state initialisation
# -----------------------------------------------------------------------
def init_state() -> None:
    defaults = {
        "history":      [],
        "sim_count":    0,
        "running":      False,
        "failure_rate": 0.05,
        "interval":     1.0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main() -> None:
    init_state()
    predictor = load_predictor()

    # ── Title ────────────────────────────────────────────────────────
    st.title("🏭 Tata Steel — Machine Failure Prediction")
    st.caption("Real-time predictive maintenance dashboard · simulated sensor feed")

    # ── Sidebar controls ─────────────────────────────────────────────
    controls = sidebar_controls()

    # Detect param changes — reset simulator when failure_rate changes
    if controls["failure_rate"] != st.session_state.failure_rate:
        st.session_state.failure_rate = controls["failure_rate"]

    if controls["interval"] != st.session_state.interval:
        st.session_state.interval = controls["interval"]

    st.session_state.running = controls["running"]

    # Manual predict form always visible
    manual_predict_form(predictor)

    # ── Generate one reading if simulation is running ─────────────────
    if st.session_state.running:
        sim = SteelPlantSimulator(
            failure_rate=st.session_state.failure_rate,
            seed=None,
        )
        # Fast-forward counter so IDs stay unique across reruns
        sim._counter = st.session_state.sim_count

        raw = sim._sample_reading()
        st.session_state.sim_count = sim._counter

        gt = raw.pop("_simulated_failure")
        result = predictor.predict_single(raw)

        record = {**raw, **result, "_ground_truth": gt}
        st.session_state.history.append(record)

        # Keep only the last N readings
        limit = controls["history_limit"]
        if len(st.session_state.history) > limit:
            st.session_state.history = st.session_state.history[-limit:]

    history = st.session_state.history
    hist_df = pd.DataFrame(history) if history else pd.DataFrame()

    # ── Metric row ────────────────────────────────────────────────────
    stats = failure_summary(history)
    metric_row(
        total=stats["total"],
        failures=stats["failures"],
        rate=stats["rate"],
        latest_prob=stats["latest_prob"],
    )

    st.divider()

    # ── Latest reading ────────────────────────────────────────────────
    if history:
        latest_reading_box(history[-1])
    else:
        st.info("Toggle **Run Simulation** in the sidebar to start the live feed.")

    st.divider()

    # ── Gauge + Sensor trend ──────────────────────────────────────────
    col_gauge, col_trend = st.columns([1, 2])

    with col_gauge:
        st.plotly_chart(
            probability_gauge(stats["latest_prob"]),
            use_container_width=True,
        )

    with col_trend:
        if not hist_df.empty:
            st.plotly_chart(sensor_trend(hist_df), use_container_width=True)
        else:
            st.empty()

    # ── Probability timeline ──────────────────────────────────────────
    if not hist_df.empty:
        st.plotly_chart(probability_timeline(hist_df), use_container_width=True)

    # ── Failure mode bar + Alert table ───────────────────────────────
    col_bar, col_alerts = st.columns([1, 2])

    with col_bar:
        st.subheader("Failure Mode Breakdown")
        if not hist_df.empty:
            st.plotly_chart(failure_mode_bar(hist_df), use_container_width=True)
        else:
            st.caption("No data yet.")

    with col_alerts:
        st.subheader("🚨 Failure Alerts")
        alerts_df = get_alerts(history)
        if alerts_df.empty:
            st.success("No failures detected in current window.")
        else:
            st.dataframe(
                alerts_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Probability": st.column_config.TextColumn("Probability"),
                    "ID":          st.column_config.NumberColumn("ID", format="%d"),
                },
            )

    # ── Auto-rerun loop ───────────────────────────────────────────────
    if st.session_state.running:
        time.sleep(st.session_state.interval)
        st.rerun()


if __name__ == "__main__":
    main()
