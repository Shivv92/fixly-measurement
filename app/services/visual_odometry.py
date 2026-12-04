"""Calibrated two-view visual odometry for tracking checks between captured frames."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.services.vision import decode_bgr


@dataclass(frozen=True)
class TrackingResult:
    tracked: bool
    inlier_count: int
    rotation: list[list[float]] | None
    translation_direction: list[float] | None
    warning: str | None = None


def estimate_motion(first: bytes, second: bytes, camera_matrix: list[list[float]]) -> TrackingResult:
    """Estimate relative motion from a calibrated image pair; reports tracking loss safely."""
    first_gray = cv2.cvtColor(decode_bgr(first), cv2.COLOR_BGR2GRAY)
    second_gray = cv2.cvtColor(decode_bgr(second), cv2.COLOR_BGR2GRAY)
    detector = cv2.ORB_create(nfeatures=3_000)
    points_a, descriptors_a = detector.detectAndCompute(first_gray, None)
    points_b, descriptors_b = detector.detectAndCompute(second_gray, None)
    if descriptors_a is None or descriptors_b is None:
        return TrackingResult(False, 0, None, None, "Tracking lost: no stable visual features.")
    matches = list(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(descriptors_a, descriptors_b))
    if len(matches) < 12:
        return TrackingResult(False, len(matches), None, None, "Tracking lost: insufficient feature matches.")
    matches.sort(key=lambda item: item.distance)
    coordinates_a = np.float32([points_a[item.queryIdx].pt for item in matches])
    coordinates_b = np.float32([points_b[item.trainIdx].pt for item in matches])
    essential, mask = cv2.findEssentialMat(coordinates_a, coordinates_b, np.array(camera_matrix), cv2.RANSAC, 0.999, 1.0)
    if essential is None or mask is None:
        return TrackingResult(False, 0, None, None, "Tracking lost: no stable epipolar geometry.")
    inliers, rotation, translation, pose_mask = cv2.recoverPose(essential, coordinates_a, coordinates_b, np.array(camera_matrix), mask=mask)
    if inliers < 12:
        return TrackingResult(False, int(inliers), None, None, "Tracking lost: too few geometric inliers.")
    return TrackingResult(True, int(inliers), rotation.tolist(), translation.reshape(-1).tolist())
