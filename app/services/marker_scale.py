"""ArUco marker detection for absolute scale and pose validation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.services.vision import decode_bgr


@dataclass(frozen=True)
class MarkerDetection:
    marker_ids: list[int]
    detected: bool
    warnings: list[str]


@dataclass(frozen=True)
class MarkerConsistency:
    verified: bool
    shared_marker_ids: list[int]
    warning: str | None = None


@dataclass(frozen=True)
class MarkerPoseResult:
    verified: bool
    marker_ids: list[int]
    reprojection_error_px: float | None
    warning: str | None = None


def _detect(image: np.ndarray, dictionary: cv2.aruco.Dictionary) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Support the OpenCV 4 procedural API and the OpenCV 5 detector object API."""
    if hasattr(cv2.aruco, "detectMarkers"):
        corners, ids, _ = cv2.aruco.detectMarkers(image, dictionary)
    else:
        corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
    return corners, ids


def detect_aruco(contents: bytes) -> MarkerDetection:
    """Detect 4x4 ArUco markers; pose requires a trusted camera calibration."""
    image = decode_bgr(contents)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids = _detect(image, dictionary)
    if ids is None or not corners:
        return MarkerDetection([], False, ["No ArUco marker detected; absolute scale is unverified."])
    return MarkerDetection(ids.flatten().astype(int).tolist(), True, [])


def detect_apriltag(contents: bytes) -> MarkerDetection:
    """Detect AprilTag 36h11 markers through OpenCV's ArUco-compatible implementation."""
    image = decode_bgr(contents)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    corners, ids = _detect(image, dictionary)
    if ids is None or not corners:
        return MarkerDetection([], False, ["No AprilTag detected; absolute scale is unverified."])
    return MarkerDetection(ids.flatten().astype(int).tolist(), True, [])


def verify_marker_consistency(images: list[bytes]) -> MarkerConsistency:
    """Require a common physical marker across all views before accepting absolute scale."""
    if not images:
        raise ValueError("At least one image is required for marker verification.")
    detected_sets: list[set[int]] = []
    for image in images:
        aruco_ids = set(detect_aruco(image).marker_ids)
        tag_ids = set(detect_apriltag(image).marker_ids)
        detected_sets.append(aruco_ids | tag_ids)
    shared = set.intersection(*detected_sets)
    if not shared:
        return MarkerConsistency(False, [], "No common reference marker is visible in every view.")
    return MarkerConsistency(True, sorted(shared))


def estimate_aruco_pose(
    contents: bytes, camera_matrix: list[list[float]], distortion_coefficients: list[float], marker_size_mm: float
) -> MarkerPoseResult:
    """Estimate marker pose using calibrated intrinsics and reject high reprojection error."""
    if marker_size_mm <= 0:
        raise ValueError("Marker size must be positive.")
    image = decode_bgr(contents)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids = _detect(image, dictionary)
    if ids is None or not corners:
        return MarkerPoseResult(False, [], None, "No ArUco marker was found for scale verification.")
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    distortion = np.asarray(distortion_coefficients, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("Camera matrix must be 3×3.")
    half = marker_size_mm / 2
    object_points = np.array(
        [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64
    )
    errors: list[float] = []
    for marker_corners in corners:
        success, rotation, translation = cv2.solvePnP(
            object_points, marker_corners.reshape(4, 2), matrix, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not success:
            continue
        projected, _ = cv2.projectPoints(object_points, rotation, translation, matrix, distortion)
        errors.append(float(np.linalg.norm(projected.reshape(4, 2) - marker_corners.reshape(4, 2), axis=1).mean()))
    if not errors:
        return MarkerPoseResult(False, ids.flatten().astype(int).tolist(), None, "Marker pose could not be estimated.")
    error = sum(errors) / len(errors)
    if error > 1.0:
        return MarkerPoseResult(False, ids.flatten().astype(int).tolist(), error, "Marker reprojection error exceeds 1 pixel.")
    return MarkerPoseResult(True, ids.flatten().astype(int).tolist(), error)
