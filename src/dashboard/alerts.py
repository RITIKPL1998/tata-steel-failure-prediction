"""
Alert table logic — extracts and formats failure events from the reading history.
"""

import pandas as pd

FAILURE_MODES = ["HDF", "OSF", "PWF", "TWF"]
MODE_FULL_NAMES = {
    "HDF": "Heat Dissipation",
    "OSF": "Overstrain",
    "PWF": "Power/Process",
    "TWF": "Tool Wear",
}


def get_alerts(history: list[dict]) -> pd.DataFrame:
    """Return a formatted DataFrame of all predicted failures from history."""
    if not history:
        return pd.DataFrame()

    df = pd.DataFrame(history)
    if "machine_failure_predicted" not in df.columns:
        return pd.DataFrame()

    failures = df[df["machine_failure_predicted"] == 1].copy()
    if failures.empty:
        return pd.DataFrame()

    # Which failure modes were active
    def active_modes(row):
        modes = [MODE_FULL_NAMES[m] for m in FAILURE_MODES if row.get(f"{m}_predicted", 0) == 1]
        return ", ".join(modes) if modes else "Undetermined"

    failures["Failure Modes"] = failures.apply(active_modes, axis=1)

    # Rename and select display columns
    rename = {
        "id":                           "ID",
        "Type":                         "Type",
        "Rotational speed [rpm]":       "RPM",
        "Torque [Nm]":                  "Torque",
        "Tool wear [min]":              "Tool Wear",
        "machine_failure_probability":  "Probability",
    }
    cols = [c for c in rename if c in failures.columns] + ["Failure Modes"]
    result = failures[cols].rename(columns=rename)

    type_map = {0: "L", 1: "M", 2: "H"}
    if "Type" in result.columns:
        result["Type"] = result["Type"].map(type_map).fillna(result["Type"])

    if "Probability" in result.columns:
        result["Probability"] = result["Probability"].map("{:.1%}".format)

    for col in ["RPM", "Torque", "Tool Wear"]:
        if col in result.columns:
            result[col] = result[col].round(1)

    return result.reset_index(drop=True)


def failure_summary(history: list[dict]) -> dict:
    """Quick stats for the metric cards."""
    if not history:
        return {"total": 0, "failures": 0, "rate": 0.0, "latest_prob": 0.0}

    df = pd.DataFrame(history)
    total = len(df)
    failures = int(df.get("machine_failure_predicted", pd.Series(dtype=int)).sum()) if "machine_failure_predicted" in df.columns else 0
    rate = failures / total if total > 0 else 0.0
    latest_prob = float(df["machine_failure_probability"].iloc[-1]) if "machine_failure_probability" in df.columns else 0.0

    return {
        "total":       total,
        "failures":    failures,
        "rate":        rate,
        "latest_prob": latest_prob,
    }
