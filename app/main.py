from fastapi.middleware.cors import CORSMiddleware
import os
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
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
    return {"status": "ok", "service": "fixly-measurement-engine", "build_sha": (os.getenv("RENDER_GIT_COMMIT") or "local")[:12]}


@app.get("/")
def scan_screen() -> FileResponse:
    return FileResponse("app/static/index.html")


@app.post("/validate-scan-quality")
async def validate_scan_quality(
    front: UploadFile = File(...), side: UploadFile = File(...), back: UploadFile = File(...)
) -> dict[str, object]:
    """Report image quality, MediaPipe pose/orientation checks, and ArUco scale markers."""
    front_bytes, side_bytes, back_bytes = await read_upload(front), await read_upload(side), await read_upload(back)
    _wt_check_upload_size(front_bytes, 'Front')
    _wt_check_upload_size(side_bytes, 'Side')
    _wt_check_upload_size(back_bytes, 'Back')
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


def apply_weight_constraint(
    measurements: dict,
    height_cm: float,
    weight_kg: float | None,
    clothing_fit: str = "regular",
    body_build: str = "average",
    validation=None,
) -> None:
    """Fuse visual pose measurements with height+weight physics, clothing bulk removal, and anatomical guards."""
    if not weight_kg or weight_kg <= 0 or height_cm <= 0:
        return

    h_m = height_cm / 100.0
    g = (weight_kg / h_m) ** 0.5
    bmi = weight_kg / (h_m * h_m)

    fit_key = (clothing_fit or "regular").strip().lower()
    build_key = (body_build or "average").strip().lower()

    # (clothing_girth_multiplier, visual_trust_weight, clamp_low, clamp_high)
    cloth_scale, girth_vis_w, lo_mult, hi_mult = {
        "fitted":  (1.00, 0.50, 0.90, 1.10),
        "regular": (0.97, 0.35, 0.90, 1.07),
        "loose":   (0.93, 0.20, 0.92, 1.05),
    }.get(fit_key, (0.97, 0.35, 0.90, 1.07))

    # Pose-quality adaptive fusion: reduce camera trust when pose/angle is imperfect
    skeletal_quality = 1.0
    if validation is not None and getattr(validation, "images", None):
        girth_quality = 1.0
        for img_res in validation.images:
            checks = getattr(img_res, "checks", {}) or {}
            metrics = getattr(img_res, "metrics", {}) or {}
            view_name = str(getattr(img_res, "view", "")).lower()
            if checks.get("arms_clear_of_torso") is False:
                girth_quality *= 0.65
                hi_mult = max(1.03, hi_mult - 0.03)
            if "side" in view_name and float(metrics.get("shoulder_to_torso_ratio", 0.0) or 0.0) > 0.30:
                girth_quality *= 0.75
            tilt = float(metrics.get("shoulder_tilt_deg", 0.0) or 0.0)
            lean = float(metrics.get("spine_lean_deg", 0.0) or 0.0)
            if tilt > 4.0:
                skeletal_quality *= 0.85
            if lean > 5.0:
                skeletal_quality *= 0.85
        girth_vis_w = max(0.12, girth_vis_w * girth_quality)

    # Mass redistribution at fixed height & weight
    b_shift = {
        "athletic": {"chest": 2.5, "shoulder": 1.2, "waist": -5.0, "stomach": -5.0, "bicep": 1.5, "neck": 0.8},
        "average":  {"chest": 0.0, "shoulder": 0.0, "waist":  0.0, "stomach":  0.0, "bicep": 0.0, "neck": 0.0},
        "fuller":   {"chest":-1.0, "shoulder":-0.6, "waist":  5.5, "stomach":  6.0, "bicep":-0.8, "neck": 0.3},
    }.get(build_key, {"chest": 0.0, "shoulder": 0.0, "waist": 0.0, "stomach": 0.0, "bicep": 0.0, "neck": 0.0})

    def get_val(k: str) -> float | None:
        item = measurements.get(k)
        if item is None:
            return None
        return float(item.value_cm if hasattr(item, "value_cm") else item["value_cm"])

    def set_val(k: str, val: float) -> None:
        item = measurements.get(k)
        if item is None:
            return
        rounded = round(float(val), 2)
        if hasattr(item, "value_cm"):
            item.value_cm = rounded
        else:
            item["value_cm"] = rounded

    exp_chest = 14.35 * g + 0.02 * height_cm - 3.2 + b_shift["chest"]
    exp_waist = 18.2 * g - 25.0 + b_shift["waist"]
    exp_hip = 17.0 * g - 3.8
    exp_bicep = 6.5 * g - 7.5 + b_shift["bicep"]
    exp_shoulder = 0.165 * height_cm + 2.9 * g + 0.5 + b_shift["shoulder"]
    exp_neck = 6.2 * g + 0.2 + b_shift["neck"]
    exp_elbow = 4.6 * g - 1.2
    exp_forearm = 3.8 * g + 3.2
    exp_wrist = 2.4 * g + 3.8
    exp_armhole = 0.44 * exp_chest + 10.5
    exp_sleeve = 0.342 * height_cm - 0.5
    exp_shirt = 0.395 * height_cm - 1.5 + max(0.0, (bmi - 24.0) * 0.4)
    exp_back_len = 0.295 * height_cm + max(0.0, (bmi - 23.0) * 0.35)
    exp_front_len = exp_back_len + max(-2.0, (bmi - 22.0) * 0.6)
    exp_back_w = exp_shoulder - 4.8

    # 1. Girth priors (strip clothing bulk on clothed segments; protect collapsed wrist)
    girth_priors = {
        "chest_circumference": exp_chest,
        "upper_chest": exp_chest + 5.5,
        "waist_circumference": exp_waist,
        "stomach_circumference": exp_waist - 3.3 + (b_shift["stomach"] - b_shift["waist"]),
        "hip_circumference": exp_hip,
        "neck_circumference": exp_neck,
        "bicep_circumference": exp_bicep,
        "upper_arm_circumference": exp_bicep + 1.0,
        "elbow_circumference": exp_elbow,
        "forearm_circumference": exp_forearm,
        "wrist_circumference": exp_wrist,
        "armhole_circumference": exp_armhole,
    }
    bare_keys = {"neck_circumference", "wrist_circumference"}
    for key, expected in girth_priors.items():
        raw = get_val(key)
        if raw is None:
            continue
        if key == "wrist_circumference" and raw < 14.5:
            set_val(key, expected)
            continue
        adj = raw if key in bare_keys else raw * cloth_scale
        clamped = max(expected * lo_mult, min(expected * hi_mult, adj))
        set_val(key, clamped * girth_vis_w + expected * (1.0 - girth_vis_w))

    # 2. Skeletal lengths & widths (higher camera trust, guarded against pose/tilt spikes)
    skeletal_priors = {
        "shoulder_width": (exp_shoulder,  0.45, 0.90, 1.10),
        "back_width":     (exp_back_w,    0.40, 0.88, 1.12),
        "sleeve_length":  (exp_sleeve,    0.55, 0.92, 1.08),
        "shirt_length":   (exp_shirt,     0.50, 0.92, 1.08),
        "back_length":    (exp_back_len,  0.45, 0.90, 1.10),
        "front_length":   (exp_front_len, 0.45, 0.88, 1.12),
    }
    for key, (expected, vis_w, lo, hi) in skeletal_priors.items():
        raw = get_val(key)
        if raw is None:
            continue
        clamped = max(expected * lo, min(expected * hi, raw))
        eff_w = vis_w * skeletal_quality
        set_val(key, clamped * eff_w + expected * (1.0 - eff_w))

    # 3. Cross-measurement anatomical consistency guards
    bicep = get_val("bicep_circumference")
    upper_arm = get_val("upper_arm_circumference")
    if bicep is not None and upper_arm is not None and upper_arm < bicep + 0.5:
        set_val("upper_arm_circumference", bicep + 0.5)

    elbow = get_val("elbow_circumference")
    if bicep is not None and elbow is not None and elbow > bicep - 1.5:
        elbow = bicep - 1.5
        set_val("elbow_circumference", elbow)

    forearm = get_val("forearm_circumference")
    if elbow is not None and forearm is not None and forearm > elbow:
        forearm = elbow
        set_val("forearm_circumference", forearm)

    wrist = get_val("wrist_circumference")
    if forearm is not None and wrist is not None and wrist > forearm - 4.0:
        set_val("wrist_circumference", forearm - 4.0)

    shoulder = get_val("shoulder_width")
    back_w = get_val("back_width")
    if shoulder is not None and back_w is not None and back_w > shoulder - 2.5:
        set_val("back_width", shoulder - 2.5)

    chest = get_val("chest_circumference")
    chest_d = get_val("chest_depth")
    if chest is not None and chest_d is not None:
        exp_cd = chest * 0.265
        clamped_cd = max(exp_cd * 0.88, min(exp_cd * 1.12, chest_d))
        set_val("chest_depth", clamped_cd * 0.40 + exp_cd * 0.60)

    waist = get_val("waist_circumference")
    waist_d = get_val("waist_depth")
    if waist is not None and waist_d is not None:
        exp_wd = waist * 0.275
        clamped_wd = max(exp_wd * 0.88, min(exp_wd * 1.12, waist_d))
        set_val("waist_depth", clamped_wd * 0.40 + exp_wd * 0.60)

    neck = get_val("neck_circumference")
    neck_w = get_val("neck_width")
    if neck is not None and neck_w is not None:
        exp_nw = (neck / 3.14159) * 1.06
        clamped_nw = max(exp_nw * 0.90, min(exp_nw * 1.10, neck_w))
        set_val("neck_width", clamped_nw * 0.40 + exp_nw * 0.60)

_WT_MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(12 * 1024 * 1024)))

def _wt_check_upload_size(raw: bytes, label: str) -> None:
    if len(raw) > _WT_MAX_UPLOAD_BYTES:
        mb = _WT_MAX_UPLOAD_BYTES / (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"{label} photo exceeds {mb:.0f}MB limit. Please retake or compress and retry.",
        )

@app.post("/measure", response_model=MeasurementResponse)
async def measure(
    height_cm: float = Form(..., gt=80, lt=260),
    weight_kg: float | None = Form(default=None, gt=25, lt=250),
    clothing_fit: str = Form(default="regular"),
    body_build: str = Form(default="average"),
    front: UploadFile = File(...),
    side: UploadFile = File(...),
    back: UploadFile = File(...),
    capture_protocol: str | None = Form(default=None),
) -> MeasurementResponse:
    protocol_result = validate_capture_protocol(parse_protocol(capture_protocol))
    front_bytes, side_bytes, back_bytes = await read_upload(front), await read_upload(side), await read_upload(back)
    _wt_check_upload_size(front_bytes, 'Front')
    _wt_check_upload_size(side_bytes, 'Side')
    _wt_check_upload_size(back_bytes, 'Back')
    _wt_pose_cache = {}
    import app.services.image_validation as _iv_mod
    _orig_iv_analyze = _iv_mod.analyze_pose
    def _cached_analyze(img, _view_key):
        res = _orig_iv_analyze(img)
        _wt_pose_cache[_view_key] = res
        return res
    try:
        _iv_mod.analyze_pose = lambda img: _cached_analyze(img, "front")
        _v_front = validate_image(front_bytes, View.FRONT)
        _iv_mod.analyze_pose = lambda img: _cached_analyze(img, "side")
        _v_side = validate_image(side_bytes, View.SIDE)
        _iv_mod.analyze_pose = lambda img: _cached_analyze(img, "back")
        _v_back = validate_image(back_bytes, View.BACK)
        validation = ImageValidationResponse(
            suitable=protocol_result.accepted,
            images=[_v_front, _v_side, _v_back],
            capture_protocol=protocol_result,
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"{type(error).__name__}: {error}") from error
    finally:
        _iv_mod.analyze_pose = _orig_iv_analyze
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
            _wt_pose_cache.get("front") or analyze_pose(front_img),
            _wt_pose_cache.get("side") or analyze_pose(side_img),
            _wt_pose_cache.get("back") or analyze_pose(back_img),
            height_cm,
            aruco_scales=aruco_scales,
        )
        apply_weight_constraint(measurements, height_cm, weight_kg, clothing_fit=clothing_fit, body_build=body_build, validation=validation)
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
    gc.collect()
    return MeasurementResponse(status="completed", measurements=measurements, validation=validation)

# === Whiite Terrain Stability & Memory Protection (Render 512MB Safe) ===
import asyncio as _wt_asyncio
import gc as _wt_gc
from fastapi.responses import JSONResponse as _wt_JSONResponse

_wt_measure_lock = _wt_asyncio.Semaphore(1)


@app.middleware("http")
async def _wt_stability_middleware(request, call_next):
    if request.url.path == "/measure":
        async with _wt_measure_lock:
            try:
                return await call_next(request)
            except Exception as exc:
                return _wt_JSONResponse(
                    status_code=500,
                    content={"detail": f"Scan processing failed ({type(exc).__name__}). Please retake clear photos and retry."},
                )
            finally:
                _wt_gc.collect()
    return await call_next(request)
