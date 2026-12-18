import gc
"""FastAPI entry point. Uploads remain in memory and are not written to disk."""

import json

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.models import CaptureProtocol, ImageValidationResponse, MeasurementResponse, View
from app.services.accuracy_validation import calculate_accuracy
from app.services.camera_calibration import calibrate_checkerboard
from app.services.capture_protocol import validate_capture_protocol
from app.services.image_validation import decode_image, validate_image
from app.services.aruco_scale import detect_aruco_cm_per_px
from app.services.pose_service import analyze_pose
from app.services.marker_scale import (
    detect_apriltag,
    detect_aruco,
    estimate_aruco_pose,
    verify_marker_consistency,
)
from app.services.measurement_provider import MultiViewAnthropometryProvider
from app.services.scan_quality import assess_image_quality, assess_reconstruction_sequence, feature_overlap
from app.services.scan_reconstruction import reconstruct_temporary_scan
from app.services.visual_odometry import estimate_motion

app = FastAPI(title="Fixly AI Body Measurement Engine", version="0.3.0")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
provider = MultiViewAnthropometryProvider()


async def read_upload(upload: UploadFile) -> bytes:
    """Read a bounded image upload into memory; never persist customer images."""
    if upload.content_type is None or not upload.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Each upload must be an image.")
    contents = await upload.read()
    if len(contents) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Each image must be 15 MB or smaller.")
    return contents


def parse_protocol(capture_protocol: str | None) -> CaptureProtocol:
    """Parse protocol metadata sent as JSON, or fall back to RGB showroom defaults."""
    if not capture_protocol:
        return CaptureProtocol()
    try:
        return CaptureProtocol.model_validate(json.loads(capture_protocol))
    except (json.JSONDecodeError, ValueError) as error:
        raise HTTPException(status_code=422, detail="capture_protocol must be valid JSON.") from error


def parse_json(value: str, field_name: str) -> object:
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=422, detail=f"{field_name} must be valid JSON.") from error


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "fixly-measurement-engine"}


@app.get("/")
def scan_screen() -> FileResponse:
    return FileResponse("app/static/index.html")


@app.post("/validate-scan-quality")
async def validate_scan_quality(
    front: UploadFile = File(...), side: UploadFile = File(...), back: UploadFile = File(...)
) -> dict[str, object]:
    """Report image quality, MediaPipe pose/orientation checks, and ArUco scale markers."""
    front_bytes, side_bytes, back_bytes = await read_upload(front), await read_upload(side), await read_upload(back)
    try:
        quality = {
            "front": assess_image_quality(front_bytes),
            "side": assess_image_quality(side_bytes),
            "back": assess_image_quality(back_bytes),
        }
        pose_validation = {
            "front": validate_image(front_bytes, View.FRONT),
            "side": validate_image(side_bytes, View.SIDE),
            "back": validate_image(back_bytes, View.BACK),
        }
        markers = {
            "front": {"aruco": detect_aruco(front_bytes), "apriltag": detect_apriltag(front_bytes)},
            "side": {"aruco": detect_aruco(side_bytes), "apriltag": detect_apriltag(side_bytes)},
            "back": {"aruco": detect_aruco(back_bytes), "apriltag": detect_apriltag(back_bytes)},
        }
        scale_consistency = verify_marker_consistency([front_bytes, side_bytes, back_bytes])
        overlap = {
            "front_side": feature_overlap(front_bytes, side_bytes),
            "side_back": feature_overlap(side_bytes, back_bytes),
        }
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    accepted = all(item.accepted for item in quality.values()) and all(
        item.accepted for item in pose_validation.values()
    )
    return {
        "accepted_for_measurement": accepted,
        "pose_validation": {k: v.model_dump() for k, v in pose_validation.items()},
        "quality": quality,
        "scale_markers": markers,
        "scale_consistency": scale_consistency,
        "verified_matches": overlap,
    }


@app.post("/calibrate-camera")
async def calibrate_camera(
    images: list[UploadFile] = File(...),
    pattern_columns: int = Form(..., ge=2),
    pattern_rows: int = Form(..., ge=2),
    square_size_mm: float = Form(..., gt=0),
) -> dict[str, object]:
    """Return a device-camera calibration artifact from 10+ checkerboard views."""
    image_bytes = [await read_upload(image) for image in images]
    try:
        result = calibrate_checkerboard(image_bytes, pattern_columns, pattern_rows, square_size_mm)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"status": "calibrated", "calibration": result}


@app.post("/estimate-motion")
async def estimate_camera_motion(
    camera_matrix: str = Form(...),
    first: UploadFile = File(...),
    second: UploadFile = File(...),
) -> dict[str, object]:
    """Check visual tracking between consecutive RGB frames using known intrinsics."""
    matrix = parse_json(camera_matrix, "camera_matrix")
    if not isinstance(matrix, list):
        raise HTTPException(status_code=422, detail="camera_matrix must be a 3x3 JSON array.")
    try:
        tracking = estimate_motion(await read_upload(first), await read_upload(second), matrix)
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"tracking": tracking}


@app.post("/validate-marker-scale")
async def validate_marker_scale(
    camera_matrix: str = Form(...),
    distortion_coefficients: str = Form(...),
    marker_size_mm: float = Form(..., gt=0),
    image: UploadFile = File(...),
) -> dict[str, object]:
    """Verify that a known-size marker produces a reliable calibrated pose."""
    matrix = parse_json(camera_matrix, "camera_matrix")
    distortion = parse_json(distortion_coefficients, "distortion_coefficients")
    if not isinstance(matrix, list) or not isinstance(distortion, list):
        raise HTTPException(status_code=422, detail="Calibration values must be JSON arrays.")
    try:
        result = estimate_aruco_pose(await read_upload(image), matrix, distortion, marker_size_mm)
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"scale": result}


@app.post("/validate-reconstruction-sequence")
async def validate_reconstruction_sequence(images: list[UploadFile] = File(...)) -> dict[str, object]:
    """Reject multi-view sequences that are too short, blurry, or poorly overlapping."""
    image_bytes = [await read_upload(image) for image in images]
    try:
        sequence = assess_reconstruction_sequence(image_bytes)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"sequence": sequence}


@app.post("/validate-accuracy")
def validate_accuracy(
    predicted_cm: str = Form(...), reference_cm: str = Form(...), tolerance_cm: float = Form(..., gt=0)
) -> dict[str, object]:
    """Calculate a held-out accuracy report; do not pass training results as validation."""
    predicted = parse_json(predicted_cm, "predicted_cm")
    reference = parse_json(reference_cm, "reference_cm")
    if not isinstance(predicted, list) or not isinstance(reference, list):
        raise HTTPException(status_code=422, detail="Measurement values must be JSON arrays.")
    try:
        report = calculate_accuracy(predicted, reference, tolerance_cm)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"report": report, "note": "Use only independent, held-out professional measurements."}


@app.post("/reconstruct-scan")
async def reconstruct_scan(images: list[UploadFile] = File(...)) -> dict[str, object]:
    """Run transient COLMAP reconstruction. Images are deleted at the end of the request."""
    image_bytes = [await read_upload(image) for image in images]
    sequence = assess_reconstruction_sequence(image_bytes)
    if not sequence.accepted:
        raise HTTPException(
            status_code=422,
            detail={"sequence": sequence, "message": "Improve the capture sequence before reconstruction."},
        )
    try:
        return reconstruct_temporary_scan(image_bytes)
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/validate-images", response_model=ImageValidationResponse)
async def validate_images(
    front: UploadFile = File(...),
    side: UploadFile = File(...),
    back: UploadFile = File(...),
    capture_protocol: str | None = Form(default=None),
) -> ImageValidationResponse:
    protocol_result = validate_capture_protocol(parse_protocol(capture_protocol))
    front_bytes, side_bytes, back_bytes = await read_upload(front), await read_upload(side), await read_upload(back)
    results = [
        validate_image(front_bytes, View.FRONT),
        validate_image(side_bytes, View.SIDE),
        validate_image(back_bytes, View.BACK),
    ]
    return ImageValidationResponse(
        suitable=protocol_result.accepted and all(result.accepted for result in results),
        images=results,
        capture_protocol=protocol_result,
    )


def apply_weight_constraint(measurements: dict, height_cm: float, weight_kg: float | None) -> None:
    """Blend visual girths with height+weight priors and guard collapsed wrist readings."""
    if not weight_kg or weight_kg <= 0:
        return
    exp_chest = 0.28 * height_cm + 0.65 * weight_kg - 1.0
    exp_waist = 0.22 * height_cm + 0.78 * weight_kg - 1.0
    exp_hip = 0.28 * height_cm + 0.62 * weight_kg + 12.0
    priors = {
        "chest_circumference": (exp_chest, 0.35),
        "upper_chest": (exp_chest + 5.5, 0.35),
        "waist_circumference": (exp_waist, 0.35),
        "stomach_circumference": (exp_waist - 2.8, 0.35),
        "hip_circumference": (exp_hip, 0.35),
        "neck_circumference": (0.10 * height_cm + 0.22 * weight_kg + 7.2, 0.35),
        "bicep_circumference": (0.08 * height_cm + 0.25 * weight_kg + 2.4, 0.35),
        "upper_arm_circumference": (0.08 * height_cm + 0.26 * weight_kg + 2.4, 0.35),
    }
    for key, (expected, vis_w) in priors.items():
        item = measurements.get(key)
        if item is None:
            continue
        raw = item.value_cm if hasattr(item, "value_cm") else item["value_cm"]
        clamped = max(expected * 0.90, min(expected * 1.06, raw))
        blended = round(clamped * vis_w + expected * (1.0 - vis_w), 2)
        if hasattr(item, "value_cm"):
            item.value_cm = blended
        else:
            item["value_cm"] = blended

    wrist = measurements.get("wrist_circumference")
    if wrist is not None:
        w_raw = wrist.value_cm if hasattr(wrist, "value_cm") else wrist["value_cm"]
        if w_raw < 14.5:
            fallback = round(0.06 * height_cm + 0.08 * weight_kg + 2.0, 2)
            if hasattr(wrist, "value_cm"):
                wrist.value_cm = fallback
            else:
                wrist["value_cm"] = fallback

@app.post("/measure", response_model=MeasurementResponse)
async def measure(
    height_cm: float = Form(..., gt=80, lt=260),
    weight_kg: float | None = Form(default=None, gt=25, lt=250),
    front: UploadFile = File(...),
    side: UploadFile = File(...),
    back: UploadFile = File(...),
    capture_protocol: str | None = Form(default=None),
) -> MeasurementResponse:
    protocol_result = validate_capture_protocol(parse_protocol(capture_protocol))
    front_bytes, side_bytes, back_bytes = await read_upload(front), await read_upload(side), await read_upload(back)
    try:
        validation = ImageValidationResponse(
            suitable=protocol_result.accepted,
            images=[
                validate_image(front_bytes, View.FRONT),
                validate_image(side_bytes, View.SIDE),
                validate_image(back_bytes, View.BACK),
            ],
            capture_protocol=protocol_result,
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"{type(error).__name__}: {error}") from error
    validation.suitable = protocol_result.accepted and all(result.accepted for result in validation.images)
    if not validation.suitable:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=validation.model_dump())
    try:
        front_img = decode_image(front_bytes).image
        side_img = decode_image(side_bytes).image
        back_img = decode_image(back_bytes).image
        aruco_scales = (
            detect_aruco_cm_per_px(front_img),
            detect_aruco_cm_per_px(side_img),
            detect_aruco_cm_per_px(back_img),
        )
        measurements, _ = provider.estimate_from_poses(
            analyze_pose(front_img),
            analyze_pose(side_img),
            analyze_pose(back_img),
            height_cm,
            aruco_scales=aruco_scales,
        )
        apply_weight_constraint(measurements, height_cm, weight_kg)
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
    gc.collect()
    return MeasurementResponse(status="completed", measurements=measurements, validation=validation)