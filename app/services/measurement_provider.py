"""Contract for a licensed, calibrated 3D reconstruction measurement model."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.models import MeasurementValue


class MeasurementProvider(ABC):
    """A provider must estimate from 3D geometry, never population averages."""

    @abstractmethod
    def estimate(
        self, front: bytes, side: bytes, back: bytes, height_cm: float
    ) -> dict[str, MeasurementValue]:
        """Return calibrated estimates with measurement-specific uncertainty."""


class UnconfiguredMeasurementProvider(MeasurementProvider):
    """Safe default that prevents unsupported measurements from being invented."""

    def estimate(
        self, front: bytes, side: bytes, back: bytes, height_cm: float
    ) -> dict[str, MeasurementValue]:
        raise RuntimeError(
            "No calibrated 3D measurement provider is configured. "
            "The engine will not estimate body measurements from unvalidated RGB inputs."
        )
