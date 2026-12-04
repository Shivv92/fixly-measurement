"""Checkerboard calibration using OpenCV; results must be saved per device/camera mode."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.services.vision import decode_bgr


@dataclass(frozen=True)
class CalibrationResult:
    camera_matrix: list[list[float]]
    distortion_coefficients: list[float]
    reprojection_error_px: float
    images_used: int


def calibrate_checkerboard(
    images: list[bytes], pattern_columns: int, pattern_rows: int, square_size_mm: float
) -> CalibrationResult:
    """Calibrate one physical camera mode from multiple checkerboard photographs."""
    if len(images) < 10:
        raise ValueError("At least 10 checkerboard images are required for calibration.")
    if pattern_columns < 2 or pattern_rows < 2 or square_size_mm <= 0:
        raise ValueError("Checkerboard dimensions and square size must be valid.")
    object_points = np.zeros((pattern_rows * pattern_columns, 3), np.float32)
    object_points[:, :2] = np.mgrid[0:pattern_columns, 0:pattern_rows].T.reshape(-1, 2)
    object_points *= square_size_mm
    points_3d: list[np.ndarray] = []
    points_2d: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    for contents in images:
        gray = cv2.cvtColor(decode_bgr(contents), cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (pattern_columns, pattern_rows))
        if not found:
            continue
        refined = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        points_3d.append(object_points)
        points_2d.append(refined)
        image_size = (gray.shape[1], gray.shape[0])
    if len(points_3d) < 10 or image_size is None:
        raise ValueError("Checkerboard was detected in fewer than 10 calibration images.")
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        points_3d, points_2d, image_size, None, None
    )
    if rms > 1.0:
        raise ValueError(f"Calibration reprojection error is too high ({rms:.2f} px).")
    return CalibrationResult(
        camera_matrix=matrix.tolist(),
        distortion_coefficients=distortion.reshape(-1).tolist(),
        reprojection_error_px=float(rms),
        images_used=len(points_3d),
    )
