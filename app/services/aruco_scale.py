"""Detect a showroom ArUco marker (DICT_4X4_50) and return locked cm/pixel scale."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def detect_aruco_cm_per_px(image: Image.Image, marker_size_mm: float = 150.0) -> float | None:
    """Return cm_per_px if a DICT_4X4_50 ArUco marker is clearly detected, else None."""
    rgb = np.asarray(image, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None or len(corners) == 0:
        return None

    # Use the largest detected marker's mean side length in pixels.
    best_side_px = 0.0
    for marker_corners in corners:
        pts = marker_corners.reshape(4, 2)
        sides = [
            float(np.linalg.norm(pts[i] - pts[(i + 1) % 4]))
            for i in range(4)
        ]
        mean_side = sum(sides) / 4.0
        if mean_side > best_side_px:
            best_side_px = mean_side

    if best_side_px < 20.0:
        return None

    marker_size_cm = marker_size_mm / 10.0
    return marker_size_cm / best_side_px