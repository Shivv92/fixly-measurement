"""Independent measurement-validation metrics for held-out physical measurements."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class AccuracyReport:
    samples: int
    mae_cm: float
    rmse_cm: float
    max_absolute_error_cm: float
    mape_percent: float | None
    pass_rate_percent: float


def calculate_accuracy(predicted_cm: list[float], reference_cm: list[float], tolerance_cm: float) -> AccuracyReport:
    """Compare held-out engine results to independently collected tape measurements."""
    if len(predicted_cm) != len(reference_cm) or not predicted_cm:
        raise ValueError("Predicted and reference measurement lists must have the same non-zero length.")
    if tolerance_cm <= 0:
        raise ValueError("Tolerance must be positive.")
    errors = [abs(predicted - reference) for predicted, reference in zip(predicted_cm, reference_cm)]
    non_zero_reference = [
        error / abs(reference) * 100
        for error, reference in zip(errors, reference_cm)
        if reference != 0
    ]
    return AccuracyReport(
        samples=len(errors),
        mae_cm=sum(errors) / len(errors),
        rmse_cm=sqrt(sum(error**2 for error in errors) / len(errors)),
        max_absolute_error_cm=max(errors),
        mape_percent=sum(non_zero_reference) / len(non_zero_reference) if non_zero_reference else None,
        pass_rate_percent=sum(error <= tolerance_cm for error in errors) / len(errors) * 100,
    )
