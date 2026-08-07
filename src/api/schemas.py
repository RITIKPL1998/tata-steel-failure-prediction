from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class SensorInput(BaseModel):
    """Raw sensor reading from one machine."""
    type: Literal["L", "M", "H"] = Field(..., description="Machine quality type (L/M/H)")
    air_temperature_k: float = Field(..., ge=295.0, le=305.0, description="Air temperature [K]")
    process_temperature_k: float = Field(..., ge=305.0, le=315.0, description="Process temperature [K]")
    rotational_speed_rpm: float = Field(..., ge=1000.0, le=3000.0, description="Rotational speed [rpm]")
    torque_nm: float = Field(..., ge=0.0, le=100.0, description="Torque [Nm]")
    tool_wear_min: float = Field(..., ge=0.0, le=300.0, description="Tool wear [min]")

    def to_row(self) -> dict:
        """Convert to the column names expected by the prediction pipeline."""
        return {
            "Type": self.type,
            "Air temperature [K]": self.air_temperature_k,
            "Process temperature [K]": self.process_temperature_k,
            "Rotational speed [rpm]": self.rotational_speed_rpm,
            "Torque [Nm]": self.torque_nm,
            "Tool wear [min]": self.tool_wear_min,
        }


class FailureModeResult(BaseModel):
    predicted: bool
    probability: float = Field(..., ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    machine_failure: bool
    machine_failure_probability: float = Field(..., ge=0.0, le=1.0)
    failure_modes: dict[str, FailureModeResult]
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class BatchPredictionRequest(BaseModel):
    readings: list[SensorInput] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    total: int
    failures_detected: int
    failure_rate: float
    results: list[PredictionResponse]


class SimulateRequest(BaseModel):
    n: int = Field(default=20, ge=1, le=1000, description="Number of readings to generate")
    failure_rate: float = Field(default=0.0157, ge=0.0, le=1.0)
    seed: Optional[int] = Field(default=None)


class SimulateResponse(BaseModel):
    n_generated: int
    n_failures_simulated: int   # ground truth (simulator label)
    n_failures_predicted: int   # model output
    results: list[PredictionResponse]


class InsightRequest(BaseModel):
    sensor: SensorInput
    prediction: PredictionResponse


class InsightResponse(BaseModel):
    insight: str
    recommended_action: str


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    version: str = "1.0.0"
    uptime_seconds: float
