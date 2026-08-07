from pydantic import BaseModel, Field
from typing import Literal


class SensorReading(BaseModel):
    """Single sensor reading from the steel plant floor."""
    Type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(..., alias="Air temperature [K]", ge=295.0, le=305.0)
    process_temperature_k: float = Field(..., alias="Process temperature [K]", ge=305.0, le=315.0)
    rotational_speed_rpm: float = Field(..., alias="Rotational speed [rpm]", ge=1000.0, le=3000.0)
    torque_nm: float = Field(..., alias="Torque [Nm]", ge=0.0, le=100.0)
    tool_wear_min: float = Field(..., alias="Tool wear [min]", ge=0.0, le=300.0)

    model_config = {"populate_by_name": True}


class BatchSensorReading(BaseModel):
    readings: list[SensorReading]
