"""Non-persistent MediaPipe + RGB validation of uploaded body photographs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.models import ValidationResult, View
from app.services.pose_service import LandmarkPoint, PoseAnalysis, analyze_pose

MIN_WIDTH = 720
MIN_HEIGHT = 1_000
MIN_VISIBILITY = 0.45
MIN_BODY_FILL_RATIO = 0.50
MAX_BODY_FILL_RATIO = 0.94
SIDE_SHOULDER_TORSO_THRESHOLD = 0.42
MAX_SPINE_LEAN_DEG = 10.0
MAX_SHOULDER_TILT_DEG = 8.0

NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


@dataclass(frozen=True)
class DecodedImage:
    image: Image.Image
    width: int
    height: int


def decode_image(contents: bytes) -> DecodedImage:
    """Decode an upload in memory, honor smartphone EXIF rotation, and convert to RGB."""
    try:
        probe = Image.open(BytesIO(contents))
        probe.verify()
        raw = Image.open(BytesIO(contents))
        upright = ImageOps.exif_transpose(raw).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ValueError("Upload is not a readable RGB image.") from error
    return DecodedImage(image=upright, width=upright.width, height=upright.height)


def _in_frame(point: LandmarkPoint, x_pad: float = 0.01, y_pad: float = 0.015) -> bool:
    return (x_pad <= point.x <= 1.0 - x_pad) and (y_pad <= point.y <= 1.0 - y_pad)


def _joint_ok(point: LandmarkPoint) -> bool:
    return point.visibility >= MIN_VISIBILITY and _in_frame(point)


def _check_full_body(landmarks: list[LandmarkPoint], view: View) -> bool:
    head_ok = any(_joint_ok(landmarks[idx]) for idx in (NOSE, LEFT_EAR, RIGHT_EAR))
    if view == View.SIDE:
        shoulders_ok = _joint_ok(landmarks[LEFT_SHOULDER]) or _joint_ok(landmarks[RIGHT_SHOULDER])
        hips_ok = _joint_ok(landmarks[LEFT_HIP]) or _joint_ok(landmarks[RIGHT_HIP])
        knees_ok = _joint_ok(landmarks[LEFT_KNEE]) or _joint_ok(landmarks[RIGHT_KNEE])
        ankles_ok = _joint_ok(landmarks[LEFT_ANKLE]) or _joint_ok(landmarks[RIGHT_ANKLE])
    else:
        shoulders_ok = _joint_ok(landmarks[LEFT_SHOULDER]) and _joint_ok(landmarks[RIGHT_SHOULDER])
        hips_ok = _joint_ok(landmarks[LEFT_HIP]) and _joint_ok(landmarks[RIGHT_HIP])
        knees_ok = _joint_ok(landmarks[LEFT_KNEE]) and _joint_ok(landmarks[RIGHT_KNEE])
        ankles_ok = _joint_ok(landmarks[LEFT_ANKLE]) and _joint_ok(landmarks[RIGHT_ANKLE])
    return head_ok and shoulders_ok and hips_ok and knees_ok and ankles_ok


def _measure_body_framing(analysis: PoseAnalysis) -> tuple[float, float, float]:
    """Return (body_fill_ratio, top_margin, bottom_margin) normalized to image height."""
    if analysis.segmentation_mask is not None:
        ys = np.where(analysis.segmentation_mask > 0.5)[0]
        if ys.size > 0:
            mask_h = float(analysis.segmentation_mask.shape[0])
            top = float(ys.min()) / mask_h
            bottom = float(ys.max()) / mask_h
            return bottom - top, top, 1.0 - bottom

    lms = analysis.landmarks_2d
    head_y = min(lms[NOSE].y, lms[LEFT_EAR].y, lms[RIGHT_EAR].y)
    ankle_y = max(lms[LEFT_ANKLE].y, lms[RIGHT_ANKLE].y)
    span = max(ankle_y - head_y, 0.0)
    top = max(0.0, head_y - 0.08 * span)
    bottom = min(1.0, ankle_y + 0.04 * span)
    return bottom - top, top, 1.0 - bottom


def _classify_orientation(landmarks: list[LandmarkPoint]) -> tuple[str, float, bool]:
    """Classify pose into 'front', 'side', or 'back' and flag possible horizontal mirroring."""
    l_sh, r_sh = landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER]
    l_hip, r_hip = landmarks[LEFT_HIP], landmarks[RIGHT_HIP]
    nose = landmarks[NOSE]
    ear_mid_z = 0.5 * (landmarks[LEFT_EAR].z + landmarks[RIGHT_EAR].z)

    torso_h = max(abs(0.5 * (l_hip.y + r_hip.y) - 0.5 * (l_sh.y + r_sh.y)), 1e-4)
    shoulder_width_ratio = abs(l_sh.x - r_sh.x) / torso_h

    if shoulder_width_ratio < SIDE_SHOULDER_TORSO_THRESHOLD:
        return "side", shoulder_width_ratio, False

    nose_in_front = nose.z < ear_mid_z
    rear_cam_front_order = l_sh.x > r_sh.x
    face_vis = (nose.visibility + landmarks[LEFT_EYE].visibility + landmarks[RIGHT_EYE].visibility) / 3.0

    if rear_cam_front_order and nose_in_front:
        return "front", shoulder_width_ratio, False
    if (not rear_cam_front_order) and ((not nose_in_front) or face_vis < 0.55):
        return "back", shoulder_width_ratio, False

    detected = "front" if (nose_in_front and face_vis >= 0.55) else "back"
    return detected, shoulder_width_ratio, True


def validate_image(contents: bytes, view: View) -> ValidationResult:
    """Validate resolution, framing, full-body visibility, orientation, and posture in memory."""
    try:
        decoded = decode_image(contents)
    except ValueError as error:
        return ValidationResult(
            view=view,
            accepted=False,
            checks={"readable_image": False, "sufficient_resolution": False},
            warnings=[str(error)],
        )

    sufficient_resolution = decoded.width >= MIN_WIDTH and decoded.height >= MIN_HEIGHT
    portrait = decoded.height > decoded.width
    warnings: list[str] = []
    if not sufficient_resolution:
        warnings.append(f"Use at least {MIN_WIDTH}x{MIN_HEIGHT} pixels.")
    if not portrait:
        warnings.append("Use a portrait-oriented, full-body image.")

    try:
        pose = analyze_pose(decoded.image)
    except RuntimeError as error:
        warnings.append(str(error))
        return ValidationResult(
            view=view,
            accepted=False,
            checks={
                "readable_image": True,
                "sufficient_resolution": sufficient_resolution,
                "portrait_orientation": portrait,
                "person_detected": False,
                "full_body_visible": False,
                "expected_view_verified": False,
            },
            warnings=warnings,
        )

    person_detected = pose.num_poses >= 1
    single_person = pose.num_poses == 1
    if not person_detected:
        warnings.append("No human body detected. Stand clearly in frame against a plain background.")
        return ValidationResult(
            view=view,
            accepted=False,
            checks={
                "readable_image": True,
                "sufficient_resolution": sufficient_resolution,
                "portrait_orientation": portrait,
                "person_detected": False,
                "single_person": False,
                "full_body_visible": False,
                "framing_distance_ok": False,
                "expected_view_verified": False,
                "upright_posture": False,
                "arms_clear_of_torso": False,
            },
            warnings=warnings,
            metrics={"num_poses": 0, "width": decoded.width, "height": decoded.height},
        )

    if not single_person:
        warnings.append("Multiple people detected in frame; ensure only the customer is visible.")

    lms = pose.landmarks_2d
    full_body_visible = _check_full_body(lms, view)
    if not full_body_visible:
        warnings.append("Full body from head to ankles must be completely visible inside the frame.")

    fill_ratio, top_margin, bottom_margin = _measure_body_framing(pose)
    framing_ok = (
        MIN_BODY_FILL_RATIO <= fill_ratio <= MAX_BODY_FILL_RATIO
        and top_margin >= 0.02
        and bottom_margin >= 0.02
    )
    if fill_ratio < MIN_BODY_FILL_RATIO:
        warnings.append("Subject is too far from the camera; move closer so body fills 55%-90% of height.")
    elif fill_ratio > MAX_BODY_FILL_RATIO or top_margin < 0.02 or bottom_margin < 0.02:
        warnings.append("Subject is too close to frame edges; leave small margin above head and below feet.")

    detected_view, shoulder_ratio, mirrored = _classify_orientation(lms)
    expected_view_verified = detected_view == view.value
    if not expected_view_verified:
        warnings.append(f"Expected '{view.value}' view, but pose looks like '{detected_view}'.")
    if mirrored:
        warnings.append("Image appears mirrored; capture using the phone's rear camera.")

    l_sh, r_sh = lms[LEFT_SHOULDER], lms[RIGHT_SHOULDER]
    l_hip, r_hip = lms[LEFT_HIP], lms[RIGHT_HIP]
    sh_mid_x, sh_mid_y = 0.5 * (l_sh.x + r_sh.x), 0.5 * (l_sh.y + r_sh.y)
    hip_mid_x, hip_mid_y = 0.5 * (l_hip.x + r_hip.x), 0.5 * (l_hip.y + r_hip.y)
    torso_h = max(abs(hip_mid_y - sh_mid_y), 1e-4)

    spine_lean_deg = math.degrees(math.atan2(abs(sh_mid_x - hip_mid_x), torso_h))
    shoulder_tilt_deg = (
        math.degrees(math.atan2(abs(l_sh.y - r_sh.y), max(abs(l_sh.x - r_sh.x), 1e-4)))
        if view != View.SIDE
        else 0.0
    )
    max_lean = MAX_SPINE_LEAN_DEG + (2.0 if view == View.SIDE else 0.0)
    upright_posture = spine_lean_deg <= max_lean and shoulder_tilt_deg <= MAX_SHOULDER_TILT_DEG
    if not upright_posture:
        warnings.append("Stand straight with level shoulders and keep the phone upright (avoid tilting).")

    if view == View.SIDE:
        arms_clear = True
    else:
        hip_half_w = max(0.5 * abs(l_hip.x - r_hip.x), 1e-4)
        l_wrist_sep = abs(lms[LEFT_WRIST].x - hip_mid_x) / hip_half_w
        r_wrist_sep = abs(lms[RIGHT_WRIST].x - hip_mid_x) / hip_half_w
        arms_clear = l_wrist_sep >= 1.15 and r_wrist_sep >= 1.15
        if not arms_clear:
            warnings.append("Hold arms slightly away from your hips (A-pose) so waist contours are clear.")

    checks = {
        "readable_image": True,
        "sufficient_resolution": sufficient_resolution,
        "portrait_orientation": portrait,
        "person_detected": person_detected,
        "single_person": single_person,
        "full_body_visible": full_body_visible,
        "framing_distance_ok": framing_ok,
        "expected_view_verified": expected_view_verified,
        "upright_posture": upright_posture,
        "arms_clear_of_torso": arms_clear,
    }
    return ValidationResult(
        view=view,
        accepted=all(checks.values()),
        checks=checks,
        warnings=warnings,
        metrics={
            "width": decoded.width,
            "height": decoded.height,
            "num_poses": pose.num_poses,
            "detected_view": detected_view,
            "shoulder_to_torso_ratio": round(shoulder_ratio, 3),
            "body_fill_ratio": round(fill_ratio, 3),
            "spine_lean_deg": round(spine_lean_deg, 2),
            "shoulder_tilt_deg": round(shoulder_tilt_deg, 2),
            "mirrored_suspect": mirrored,
        },
    )