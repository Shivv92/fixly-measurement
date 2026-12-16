"""Measurement provider interfaces and the multi-view RGB anthropometry engine."""

from __future__ import annotations

from typing import Protocol

from app.models import MeasurementValue
from app.services.anthropometry import compute_shirt_measurements
from app.services.aruco_scale import detect_aruco_cm_per_px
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
        self,
        front: bytes,
        side: bytes,
        back: bytes,
        height_cm: float,
        marker_size_mm: float = 150.0,
    ) -> dict[str, MeasurementValue]:
        front_img = decode_image(front).image
        side_img = decode_image(side).image
        back_img = decode_image(back).image

        aruco_scales = (
            detect_aruco_cm_per_px(front_img, marker_size_mm),
            detect_aruco_cm_per_px(side_img, marker_size_mm),
            detect_aruco_cm_per_px(back_img, marker_size_mm),
        )
        front_pose = analyze_pose(front_img)
        side_pose = analyze_pose(side_img)
        back_pose = analyze_pose(back_img)
        measurements, _ = self.estimate_from_poses(
            front_pose, side_pose, back_pose, height_cm, aruco_scales=aruco_scales
        )
        return measurements

    def estimate_from_poses(
        self,
        front_pose: PoseAnalysis | None,
        side_pose: PoseAnalysis | None,
        back_pose: PoseAnalysis | None,
        height_cm: float,
        aruco_scales: tuple[float | None, float | None, float | None] | None = None,
    ) -> tuple[dict[str, MeasurementValue], list[str]]:
        if front_pose is None or side_pose is None or back_pose is None:
            raise RuntimeError("Pose analysis must succeed on all three views before estimating measurements.")
        return compute_shirt_measurements(
            front_pose, side_pose, back_pose, height_cm, aruco_scales=aruco_scales
        )