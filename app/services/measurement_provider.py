"""Measurement provider interfaces and the multi-view RGB anthropometry engine."""

from __future__ import annotations

from typing import Protocol

from app.models import MeasurementValue
from app.services.anthropometry import compute_shirt_measurements
from app.services.image_validation import decode_image
from app.services.pose_service import PoseAnalysis, analyze_pose


class MeasurementProvider(Protocol):
    def estimate(
        self, front: bytes, side: bytes, back: bytes, height_cm: float
    ) -> dict[str, MeasurementValue]: ...


class UnconfiguredMeasurementProvider:
    """Retained for backward compatibility in tests."""

    def estimate(
        self, front: bytes, side: bytes, back: bytes, height_cm: float
    ) -> dict[str, MeasurementValue]:
        raise RuntimeError(
            "No validated body-measurement provider is configured. Configure MultiViewAnthropometryProvider."
        )


class MultiViewAnthropometryProvider:
    """Estimate all 23 men's shirt measurements from Front, Side, and Back RGB views."""

    def estimate(
        self, front: bytes, side: bytes, back: bytes, height_cm: float
    ) -> dict[str, MeasurementValue]:
        front_pose = analyze_pose(decode_image(front).image)
        side_pose = analyze_pose(decode_image(side).image)
        back_pose = analyze_pose(decode_image(back).image)
        measurements, _ = self.estimate_from_poses(front_pose, side_pose, back_pose, height_cm)
        return measurements

    def estimate_from_poses(
        self,
        front_pose: PoseAnalysis | None,
        side_pose: PoseAnalysis | None,
        back_pose: PoseAnalysis | None,
        height_cm: float,
    ) -> tuple[dict[str, MeasurementValue], list[str]]:
        if front_pose is None or side_pose is None or back_pose is None:
            raise RuntimeError("Pose analysis must succeed on all three views before estimating measurements.")
        return compute_shirt_measurements(front_pose, side_pose, back_pose, height_cm)