"""
Gemini AI insight endpoint.

POST /insights  — Given a sensor reading + prediction result, returns a
                  natural-language explanation and recommended maintenance action.

Gracefully degrades: if GEMINI_API_KEY is not set, returns a rule-based fallback
explanation so the rest of the API still works without a Gemini subscription.
"""

import sys
from pathlib import Path

from fastapi import APIRouter, Depends
from loguru import logger

from src.api.dependencies import get_predictor
from src.api.schemas import InsightRequest, InsightResponse

sys.path.append(str(Path(__file__).parent.parent.parent))
from config import GEMINI_API_KEY

router = APIRouter(tags=["insights"])

# Failure mode plain-English descriptions for the fallback
_MODE_DESCRIPTIONS = {
    "HDF": ("Heat Dissipation Failure", "Inspect and clean cooling systems; reduce process temperature load."),
    "OSF": ("Overstrain Failure", "Reduce torque and mechanical load; check tool condition."),
    "PWF": ("Power/Process Failure", "Verify power supply stability; inspect process settings."),
    "TWF": ("Tool Wear Failure", "Replace or recondition the tool immediately."),
}


def _rule_based_insight(request: InsightRequest) -> InsightResponse:
    """Fallback when Gemini is unavailable — uses simple rule-based text."""
    pred = request.prediction
    sensor = request.sensor

    if not pred.machine_failure:
        return InsightResponse(
            insight=(
                f"Machine operating normally. "
                f"Failure probability is {pred.machine_failure_probability:.1%} "
                f"(below the detection threshold). "
                f"Current tool wear is {sensor.tool_wear_min:.0f} min and "
                f"torque is {sensor.torque_nm:.1f} Nm."
            ),
            recommended_action="No action required. Continue routine monitoring.",
        )

    active_modes = [
        (mode, res) for mode, res in pred.failure_modes.items() if res.predicted
    ]

    if not active_modes:
        mode_str = "undetermined cause"
        action = "Halt machine and perform full diagnostic inspection."
    else:
        descriptions = [_MODE_DESCRIPTIONS.get(m, (m, "Inspect the related subsystem."))[0] for m, _ in active_modes]
        actions = [_MODE_DESCRIPTIONS.get(m, (m, "Inspect the related subsystem."))[1] for m, _ in active_modes]
        mode_str = " and ".join(descriptions)
        action = " ".join(actions)

    insight = (
        f"FAILURE ALERT — Machine failure predicted with "
        f"{pred.machine_failure_probability:.1%} probability. "
        f"Likely cause: {mode_str}. "
        f"Key indicators: "
        f"Rotational speed {sensor.rotational_speed_rpm:.0f} rpm, "
        f"Torque {sensor.torque_nm:.1f} Nm, "
        f"Tool wear {sensor.tool_wear_min:.0f} min, "
        f"Temp delta {sensor.process_temperature_k - sensor.air_temperature_k:.1f} K."
    )
    return InsightResponse(insight=insight, recommended_action=action)


def _gemini_insight(request: InsightRequest) -> InsightResponse:
    """Call Gemini API to generate a human-readable maintenance insight."""
    import google.generativeai as genai

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-1.5-flash")

    pred = request.prediction
    sensor = request.sensor
    active_modes = [m for m, r in pred.failure_modes.items() if r.predicted]

    prompt = f"""
You are a predictive maintenance expert for a steel manufacturing plant.
Analyze the following machine sensor data and ML model prediction, then provide:
1. A concise (2-3 sentence) plain-English explanation of what is happening.
2. A specific recommended maintenance action.

Sensor readings:
- Machine type: {sensor.type}
- Air temperature: {sensor.air_temperature_k:.1f} K
- Process temperature: {sensor.process_temperature_k:.1f} K
- Temperature difference: {sensor.process_temperature_k - sensor.air_temperature_k:.1f} K
- Rotational speed: {sensor.rotational_speed_rpm:.0f} rpm
- Torque: {sensor.torque_nm:.1f} Nm
- Tool wear: {sensor.tool_wear_min:.0f} minutes

ML Prediction:
- Machine failure predicted: {pred.machine_failure}
- Failure probability: {pred.machine_failure_probability:.1%}
- Active failure modes: {', '.join(active_modes) if active_modes else 'none detected'}
- Mode probabilities: {', '.join(f"{m}={r.probability:.1%}" for m, r in pred.failure_modes.items())}

Failure mode reference:
- TWF = Tool Wear Failure (tool degraded beyond limit)
- HDF = Heat Dissipation Failure (cooling insufficient)
- PWF = Power/Process Failure (power instability)
- OSF = Overstrain Failure (mechanical overload)

Respond in this exact JSON format:
{{"insight": "...", "recommended_action": "..."}}
"""

    response = model.generate_content(prompt)
    text = response.text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]

    import json
    parsed = json.loads(text.strip())
    return InsightResponse(
        insight=parsed["insight"],
        recommended_action=parsed["recommended_action"],
    )


@router.post("/insights", response_model=InsightResponse, summary="AI-generated maintenance insight")
def get_insight(
    request: InsightRequest,
    _predictor=Depends(get_predictor),  # ensures models are loaded
):
    """
    Generate a natural-language explanation for a prediction result.

    Uses Google Gemini if GEMINI_API_KEY is configured;
    falls back to a rule-based explanation otherwise.
    """
    if GEMINI_API_KEY:
        try:
            return _gemini_insight(request)
        except Exception as e:
            logger.warning(f"Gemini call failed ({e}), using fallback insight")

    return _rule_based_insight(request)
