"""
Reusable Streamlit UI components.
"""

import streamlit as st


# -----------------------------------------------------------------------
# Metric row — 4 KPI cards
# -----------------------------------------------------------------------
def metric_row(total: int, failures: int, rate: float, latest_prob: float) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Readings",    total)
    c2.metric("Failures Detected", failures)
    c3.metric("Failure Rate",      f"{rate:.2%}")

    prob_pct = f"{latest_prob:.1%}"
    delta_color = "inverse" if latest_prob >= 0.5 else "normal"
    c4.metric("Latest Failure Prob", prob_pct, delta=None)


# -----------------------------------------------------------------------
# Sidebar — simulation controls
# -----------------------------------------------------------------------
def sidebar_controls() -> dict:
    st.sidebar.header("Simulation Controls")

    running = st.sidebar.toggle("Run Simulation", value=st.session_state.get("running", False))

    failure_rate = st.sidebar.slider(
        "Failure Rate",
        min_value=0.0, max_value=1.0,
        value=st.session_state.get("failure_rate", 0.05),
        step=0.01,
        help="Probability that any reading is a failure (1.57% matches real data)",
    )

    interval = st.sidebar.slider(
        "Interval (seconds)",
        min_value=0.5, max_value=5.0,
        value=st.session_state.get("interval", 1.0),
        step=0.5,
        help="How fast new sensor readings arrive",
    )

    history_limit = st.sidebar.slider(
        "History Window",
        min_value=10, max_value=200,
        value=50, step=10,
        help="How many readings to keep in memory and show in charts",
    )

    st.sidebar.divider()
    if st.sidebar.button("Clear History", use_container_width=True):
        st.session_state.history = []
        st.session_state.sim_count = 0
        st.rerun()

    return {
        "running":       running,
        "failure_rate":  failure_rate,
        "interval":      interval,
        "history_limit": history_limit,
    }


# -----------------------------------------------------------------------
# Manual predict form in sidebar
# -----------------------------------------------------------------------
def manual_predict_form(predictor) -> None:
    st.sidebar.divider()
    st.sidebar.header("Manual Prediction")

    with st.sidebar.form("manual_predict"):
        m_type = st.selectbox("Machine Type", ["L", "M", "H"])
        air_t  = st.number_input("Air Temp [K]",     min_value=295.0, max_value=305.0, value=300.0, step=0.1)
        proc_t = st.number_input("Process Temp [K]", min_value=305.0, max_value=315.0, value=310.0, step=0.1)
        rpm    = st.number_input("Speed [rpm]",       min_value=1000,  max_value=3000,  value=1500,  step=10)
        torque = st.number_input("Torque [Nm]",       min_value=0.0,   max_value=100.0, value=40.0,  step=0.5)
        wear   = st.number_input("Tool Wear [min]",   min_value=0.0,   max_value=300.0, value=100.0, step=1.0)
        submitted = st.form_submit_button("Predict", use_container_width=True)

    if submitted:
        import pandas as pd
        row = {
            "Type":                     m_type,
            "Air temperature [K]":      air_t,
            "Process temperature [K]":  proc_t,
            "Rotational speed [rpm]":   float(rpm),
            "Torque [Nm]":              torque,
            "Tool wear [min]":          wear,
        }
        result = predictor.predict_single(row)

        fail = result["machine_failure_predicted"]
        prob = result["machine_failure_probability"]

        if fail:
            st.sidebar.error(f"FAILURE — {prob:.1%} probability")
            active = [m for m in ["HDF", "OSF", "PWF", "TWF"] if result.get(f"{m}_predicted")]
            if active:
                st.sidebar.warning("Failure modes: " + ", ".join(active))
        else:
            st.sidebar.success(f"OK — {prob:.1%} failure probability")


# -----------------------------------------------------------------------
# Latest reading info box
# -----------------------------------------------------------------------
def latest_reading_box(record: dict) -> None:
    type_map = {0: "L", 1: "M", 2: "H"}
    t = type_map.get(record.get("Type"), record.get("Type", "?"))
    fail = record.get("machine_failure_predicted", 0)

    status = "🔴 FAILURE PREDICTED" if fail else "🟢 Normal Operation"
    st.markdown(f"### {status}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Machine Type",  t)
    c2.metric("RPM",           f"{record.get('Rotational speed [rpm]', 0):.0f}")
    c3.metric("Torque [Nm]",   f"{record.get('Torque [Nm]', 0):.1f}")
    c4.metric("Tool Wear [min]", f"{record.get('Tool wear [min]', 0):.0f}")
