from app.main import health
from app.models import View
from app.models import CaptureProtocol
from app.services.capture_protocol import validate_capture_protocol
from app.services.scan_quality import assess_image_quality
from app.services.accuracy_validation import calculate_accuracy
from app.services.sensor_fusion import Observation, fuse_observations
from app.services.scan_reconstruction import reconstruct_temporary_scan
from app.services.marker_scale import verify_marker_consistency
from app.services.scan_quality import assess_reconstruction_sequence
from app.services.image_validation import validate_image


def test_health() -> None:
    assert health()["status"] == "ok"


def test_validate_images_rejects_non_image_uploads() -> None:
    result = validate_image(b"not an image", View.FRONT)
    assert result.accepted is False
    assert result.checks["readable_image"] is False


def test_capture_protocol_requires_all_accuracy_gates() -> None:
    protocol = CaptureProtocol(
        depth_capture=True,
        calibration_marker_mm=100,
        camera_distance_cm=250,
        fitted_clothing=True,
        neutral_pose=True,
        scan_repetitions=2,
    )
    assert validate_capture_protocol(protocol).accepted is True


def test_dark_image_is_rejected_by_quality_gate() -> None:
    import cv2
    import numpy as np

    success, encoded = cv2.imencode(".jpg", np.zeros((1000, 720, 3), dtype=np.uint8))
    assert success
    quality = assess_image_quality(encoded.tobytes())
    assert quality.accepted is False
    assert quality.brightness == 0.0


def test_accuracy_report_is_calculated_from_real_values() -> None:
    report = calculate_accuracy([100.5, 101.0], [100.0, 100.0], tolerance_cm=1.0)
    assert report.mae_cm == 0.75
    assert report.pass_rate_percent == 100.0


def test_sensor_fusion_prefers_lower_uncertainty() -> None:
    fused = fuse_observations([Observation(100, 2, "rgb"), Observation(101, 0.5, "depth")])
    assert 100.9 < fused.value_cm < 101.0


def test_reconstruction_requires_sufficient_views_before_colmap() -> None:
    try:
        reconstruct_temporary_scan([b"image"] * 19)
    except ValueError as error:
        assert "20 overlapping images" in str(error)
    else:
        raise AssertionError("Too few views must be rejected.")


def test_marker_consistency_rejects_images_without_a_common_marker() -> None:
    import cv2
    import numpy as np

    success, encoded = cv2.imencode(".jpg", np.zeros((100, 100, 3), dtype=np.uint8))
    assert success
    consistency = verify_marker_consistency([encoded.tobytes(), encoded.tobytes()])
    assert consistency.verified is False


def test_sequence_requires_twenty_or_more_views() -> None:
    result = assess_reconstruction_sequence([b"image"] * 19)
    assert result.accepted is False
    assert "20 overlapping images" in result.warnings[0]
