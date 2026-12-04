"""High-accuracy scan-capture gates.

The gates make unsuitable captures fail early. They do not themselves establish any
accuracy claim; that requires validation against independently measured ground truth.
"""

from app.models import CaptureProtocol, CaptureProtocolResult

TARGET_DISTANCE_CM = 250.0
DISTANCE_TOLERANCE_CM = 25.0
MIN_CALIBRATION_MARKER_MM = 100.0
MIN_REPETITIONS = 2


def validate_capture_protocol(protocol: CaptureProtocol) -> CaptureProtocolResult:
    checks = {
        "depth_capture": protocol.depth_capture,
        "calibration_marker": protocol.calibration_marker_mm >= MIN_CALIBRATION_MARKER_MM,
        "fixed_distance": abs(protocol.camera_distance_cm - TARGET_DISTANCE_CM)
        <= DISTANCE_TOLERANCE_CM,
        "fitted_clothing": protocol.fitted_clothing,
        "neutral_pose": protocol.neutral_pose,
        "repeat_scans": protocol.scan_repetitions >= MIN_REPETITIONS,
    }
    warnings: list[str] = []
    if not checks["depth_capture"]:
        warnings.append("Depth capture is required for the high-accuracy workflow.")
    if not checks["calibration_marker"]:
        warnings.append("Use a visible calibration marker of at least 100 mm.")
    if not checks["fixed_distance"]:
        warnings.append("Keep the camera 250 cm away (±25 cm).")
    if not checks["fitted_clothing"]:
        warnings.append("Use fitted clothing so body contours are visible.")
    if not checks["neutral_pose"]:
        warnings.append("Use the standardized neutral scan pose.")
    if not checks["repeat_scans"]:
        warnings.append("Capture at least two scans to check repeatability.")
    return CaptureProtocolResult(accepted=all(checks.values()), checks=checks, warnings=warnings)
