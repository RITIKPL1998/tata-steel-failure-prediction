"""
Plotly chart builders for the Streamlit dashboard.
Each function accepts a pandas DataFrame and returns a go.Figure.
"""

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

FAILURE_MODES = ["HDF", "OSF", "PWF", "TWF"]
MODE_COLORS = {
    "HDF": "#EF4444",   # red
    "OSF": "#F97316",   # orange
    "PWF": "#EAB308",   # yellow
    "TWF": "#8B5CF6",   # purple
}
OK_COLOR    = "#22C55E"   # green
FAIL_COLOR  = "#EF4444"   # red
GRID_COLOR  = "#1E293B"
BG_COLOR    = "#0F172A"
TEXT_COLOR  = "#94A3B8"


def _base_layout(title: str = "") -> dict:
    return dict(
        title=dict(text=title, font=dict(color=TEXT_COLOR, size=14)),
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=BG_COLOR,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=40, r=20, t=40, b=40),
        xaxis=dict(gridcolor=GRID_COLOR, showgrid=True),
        yaxis=dict(gridcolor=GRID_COLOR, showgrid=True),
    )


# -----------------------------------------------------------------------
# 1. Failure probability gauge for the latest reading
# -----------------------------------------------------------------------
def probability_gauge(probability: float) -> go.Figure:
    color = FAIL_COLOR if probability >= 0.5 else OK_COLOR
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(probability * 100, 1),
        number=dict(suffix="%", font=dict(size=36, color=color)),
        delta=dict(reference=50, valueformat=".1f"),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=TEXT_COLOR),
            bar=dict(color=color, thickness=0.3),
            bgcolor=GRID_COLOR,
            steps=[
                dict(range=[0, 50],   color="#14532D"),
                dict(range=[50, 75],  color="#713F12"),
                dict(range=[75, 100], color="#7F1D1D"),
            ],
            threshold=dict(
                line=dict(color="white", width=3),
                thickness=0.8,
                value=50,
            ),
        ),
        title=dict(text="Failure Probability", font=dict(color=TEXT_COLOR, size=13)),
    ))
    fig.update_layout(paper_bgcolor=BG_COLOR, margin=dict(l=20, r=20, t=30, b=20), height=220)
    return fig


# -----------------------------------------------------------------------
# 2. Sensor trend — RPM, Torque, Tool Wear over last N readings
# -----------------------------------------------------------------------
def sensor_trend(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=("Rotational Speed [rpm]", "Torque [Nm]", "Tool Wear [min]"),
        vertical_spacing=0.08,
    )

    x = df["id"] if "id" in df.columns else df.index

    # Colour each point: red if failure predicted, green otherwise
    colors = [FAIL_COLOR if v else OK_COLOR for v in df.get("machine_failure_predicted", [False] * len(df))]

    for row, (col, yrange) in enumerate([
        ("Rotational speed [rpm]", [1100, 2900]),
        ("Torque [Nm]",            [0, 80]),
        ("Tool wear [min]",        [0, 260]),
    ], start=1):
        if col not in df.columns:
            continue
        fig.add_trace(go.Scatter(
            x=x, y=df[col],
            mode="lines+markers",
            marker=dict(color=colors, size=5),
            line=dict(color="#475569", width=1),
            showlegend=False,
            name=col,
        ), row=row, col=1)
        fig.update_yaxes(range=yrange, gridcolor=GRID_COLOR, row=row, col=1)

    fig.update_layout(
        **_base_layout("Sensor Readings — Last 50"),
        height=380,
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR)
    return fig


# -----------------------------------------------------------------------
# 3. Failure mode bar chart
# -----------------------------------------------------------------------
def failure_mode_bar(df: pd.DataFrame) -> go.Figure:
    counts = {mode: int(df.get(f"{mode}_predicted", pd.Series([0])).sum()) for mode in FAILURE_MODES}
    fig = go.Figure(go.Bar(
        x=list(counts.keys()),
        y=list(counts.values()),
        marker_color=[MODE_COLORS[m] for m in counts],
        text=list(counts.values()),
        textposition="outside",
        textfont=dict(color=TEXT_COLOR),
    ))
    fig.update_layout(
        **_base_layout("Failure Mode Breakdown"),
        height=280,
        yaxis_title="Count",
        xaxis_title="Failure Mode",
    )
    return fig


# -----------------------------------------------------------------------
# 4. Failure probability timeline — scatter over all readings
# -----------------------------------------------------------------------
def probability_timeline(df: pd.DataFrame) -> go.Figure:
    if df.empty or "machine_failure_probability" not in df.columns:
        fig = go.Figure()
        fig.update_layout(**_base_layout("Failure Probability Timeline"), height=220)
        return fig

    x = df["id"] if "id" in df.columns else df.index
    colors = [FAIL_COLOR if v else OK_COLOR for v in df.get("machine_failure_predicted", [False] * len(df))]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x,
        y=df["machine_failure_probability"],
        mode="lines+markers",
        marker=dict(color=colors, size=6),
        line=dict(color="#334155", width=1),
        name="Failure Probability",
    ))
    fig.add_hline(y=0.5, line_dash="dash", line_color="white",
                  annotation_text="Threshold", annotation_font_color=TEXT_COLOR)
    fig.update_layout(**_base_layout("Failure Probability Timeline"), height=220)
    fig.update_yaxes(range=[0, 1], gridcolor=GRID_COLOR, tickformat=".0%")
    return fig

#ritik dewangan