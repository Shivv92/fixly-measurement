"""Typed response models shared by the API and measurement providers."""

from enum import Enum

from pydantic import BaseModel, Field


class View(str, Enum):
    FRONT = "front"
    SIDE = "side"
    BACK = "back"


class ValidationResult(BaseModel):
    view: View
    accepted: bool
    checks: dict[str, bool]
    warnings: list[str] = Field(default_factory=list)


class CaptureProtocol(BaseModel):
    """Operator-supplied facts required before a scan can enter the 3D pipeline.

    These fields are quality gates, not proof of accuracy. Production deployment should
    populate them from trusted scanner telemetry rather than user-entered values.
    """

    depth_capture: bool
    calibration_marker_mm: float = Field(gt=0)
    camera_distance_cm: float = Field(gt=0)
    fitted_clothing: bool
    neutral_pose: bool
    scan_repetitions: int = Field(ge=1, le=5)


class CaptureProtocolResult(BaseModel):
    accepted: bool
    checks: dict[str, bool]
    warnings: list[str] = Field(default_factory=list)


class ImageValidationResponse(BaseModel):
    suitable: bool
    images: list[ValidationResult]
    capture_protocol: CaptureProtocolResult | None = None


class MeasurementValue(BaseModel):
    value_cm: float = Field(gt=0)
    uncertainty_cm: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)
    category: str


class MeasurementResponse(BaseModel):
    status: str
    unit: str = "cm"
    measurements: dict[str, MeasurementValue] = Field(default_factory=dict)
    validation: ImageValidationResponse
    warnings: list[str] = Field(default_factory=list)
