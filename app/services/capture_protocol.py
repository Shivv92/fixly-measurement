"""RGB showroom scan-capture gates.

These gates fail unsuitable captures early. They do not themselves prove measurement
accuracy; accuracy must be verified against held-out tailor ground truth.
"""

from app.models import CaptureProtocol, CaptureProtocolResult

TARGET_DISTANCE_CM = 250.0
DISTANCE_TOLERANCE_CM = 35.0
MIN_CALIBRATION_MARKER_MM = 100.0


def validate_capture_protocol(protocol: CaptureProtocol) -> CaptureProtocolResult:
    marker_ok = (
        True
        if protocol.calibration_marker_mm is None
        else protocol.calibration_marker_mm >= MIN_CALIBRATION_MARKER_MM
    )
    checks = {
        "rgb_supported": True,
        "calibration_marker": marker_ok,
        "fixed_distance": abs(protocol.camera_distance_cm - TARGET_DISTANCE_CM)
        <= DISTANCE_TOLERANCE_CM,
        "fitted_clothing": protocol.fitted_clothing,
        "neutral_pose": protocol.neutral_pose,
    }
    warnings: list[str] = []
    if protocol.calibration_marker_mm is None:
        warnings.append(
            "No ArUco calibration marker specified; scale will rely on customer height alone (add a >=100 mm marker for tighter accuracy)."
        )
    elif not checks["calibration_marker"]:
        warnings.append("Use a visible calibration marker of at least 100 mm.")
    if not checks["fixed_distance"]:
        warnings.append("Keep the camera 250 cm away (+/-35 cm).")
    if not checks["fitted_clothing"]:
        warnings.append("Use fitted clothing so torso and arm contours are visible.")
    if not checks["neutral_pose"]:
        warnings.append("Stand upright in a neutral A-pose with arms slightly away from torso.")
    return CaptureProtocolResult(accepted=all(checks.values()), checks=checks, warnings=warnings)