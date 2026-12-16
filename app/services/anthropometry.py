"""Calculate all 23 men's shirt measurements from Front, Side, and Back silhouettes."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from app.models import MeasurementValue
from app.services.pose_service import PoseAnalysis
from app.services.silhouette_service import (
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    ViewSilhouette,
    build_view_silhouette,
    measure_limb_diameter_cm,
    measure_shoulder_slope_cm,
    slice_full_span_cm,
    slice_neck_width_cm,
    slice_torso_width_cm,
)

DEFAULT_CALIBRATION_PATH = Path("app/calibration_profile.json")


def _load_calibration_profile() -> dict[str, dict[str, float]]:
    path = Path(os.getenv("FIXLY_CALIBRATION_FILE", str(DEFAULT_CALIBRATION_PATH)))
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _ramanujan_circumference(width_cm: float, depth_cm: float, shape_factor: float = 1.0) -> float:
    a = max(width_cm * 0.5, 0.5)
    b = max(depth_cm * 0.5, 0.5)
    perimeter = math.pi * (3.0 * (a + b) - math.sqrt(max((3.0 * a + b) * (a + 3.0 * b), 1e-9)))
    return perimeter * shape_factor


def _torso_level_y(sil: ViewSilhouette, fraction: float) -> float:
    lms = sil.landmarks_px
    sh_y = 0.5 * (lms[LEFT_SHOULDER][1] + lms[RIGHT_SHOULDER][1])
    hip_y = 0.5 * (lms[LEFT_HIP][1] + lms[RIGHT_HIP][1])
    return sh_y + fraction * max(hip_y - sh_y, 20.0)


def _dist_cm(sil: ViewSilhouette, idx_a: int, idx_b: int) -> float:
    pa, pb = sil.landmarks_px[idx_a], sil.landmarks_px[idx_b]
    return math.hypot(pa[0] - pb[0], pa[1] - pb[1]) * sil.cm_per_px


def _safe_mean(values: list[float | None], fallback: float) -> float:
    valid = [v for v in values if v is not None and math.isfinite(v) and v > 0]
    return float(np.mean(valid)) if valid else fallback


def _bound_depth(depth_cm: float, width_cm: float, min_ratio: float, max_ratio: float) -> tuple[float, bool]:
    low = width_cm * min_ratio
    high = width_cm * max_ratio
    if low <= depth_cm <= high:
        return depth_cm, False
    return float(np.clip(depth_cm, low, high)), True


def _make_value(
    name: str,
    raw_cm: float,
    uncertainty_cm: float,
    confidence: float,
    category: str,
    calibration: dict[str, dict[str, float]],
) -> MeasurementValue:
    cal = calibration.get(name, {})
    adjusted = raw_cm * float(cal.get("scale", 1.0)) + float(cal.get("offset_cm", 0.0))
    return MeasurementValue(
        value_cm=round(max(adjusted, 0.5), 1),
        uncertainty_cm=round(max(uncertainty_cm, 0.2), 1),
        confidence=round(min(max(confidence, 0.1), 0.99), 2),
        category=category,
    )


def compute_shirt_measurements(
    front_pose: PoseAnalysis,
    side_pose: PoseAnalysis,
    back_pose: PoseAnalysis,
    height_cm: float,
    aruco_scales: tuple[float | None, float | None, float | None] | None = None,
) -> tuple[dict[str, MeasurementValue], list[str]]:
    """Compute all 23 men's shirt measurements in cm from 3-view poses and customer height."""
    warnings: list[str] = []
    calibration = _load_calibration_profile()

    f_sc, s_sc, b_sc = aruco_scales if aruco_scales is not None else (None, None, None)
    front = build_view_silhouette(front_pose, height_cm, is_side=False, cm_per_orig_px=f_sc)
    side = build_view_silhouette(side_pose, height_cm, is_side=True, cm_per_orig_px=s_sc)
    back = build_view_silhouette(back_pose, height_cm, is_side=False, cm_per_orig_px=b_sc)

    fill_ratios = [
        front.body_height_px / front.height_px,
        side.body_height_px / side.height_px,
        back.body_height_px / back.height_px,
    ]
    scale_spread = (max(fill_ratios) - min(fill_ratios)) / max(float(np.mean(fill_ratios)), 1e-4)
    if scale_spread > 0.12:
        warnings.append(
            f"Camera distance varied by ~{int(scale_spread * 100)}% between views; keep fixed camera distance for higher precision."
        )

    base_conf = float(np.mean([front.mask_quality, side.mask_quality, back.mask_quality]))
    base_conf = min(max(base_conf * (0.92 if scale_spread <= 0.12 else 0.80), 0.55), 0.92)
    if not (front.axilla_gap_found and back.axilla_gap_found):
        warnings.append(
            "Armpit separation was partially occluded in Front or Back view; hold arms slightly wider in A-pose."
        )

    # 1. Neck
    neck_w_front, front_neck_y = slice_neck_width_cm(front, is_side=False)
    neck_w_back, back_neck_y = slice_neck_width_cm(back, is_side=False)
    neck_width = float(np.clip(0.55 * neck_w_front + 0.45 * neck_w_back, 9.5, 17.5))

    neck_d_raw, _ = slice_neck_width_cm(side, is_side=True)
    neck_depth, neck_clamped = _bound_depth(neck_d_raw, neck_width, 0.82, 1.18)
    neck_circ = _ramanujan_circumference(neck_width, neck_depth, shape_factor=1.02)

    # 2. Shoulders & Back Width
    joint_sh_cm = 0.5 * (_dist_cm(front, LEFT_SHOULDER, RIGHT_SHOULDER) + _dist_cm(back, LEFT_SHOULDER, RIGHT_SHOULDER))
    deltoid_span = 0.5 * (
        slice_full_span_cm(front, _torso_level_y(front, 0.02), band_px=3)
        + slice_full_span_cm(back, _torso_level_y(back, 0.02), band_px=3)
    )
    shoulder_width = float(np.clip(0.55 * (0.90 * deltoid_span) + 0.45 * (1.24 * joint_sh_cm), 34.0, 60.0))

    back_axilla_w = slice_torso_width_cm(back, back.axilla_y, band_px=4, clamp_to_axilla=True, axilla_expand=1.05)
    back_width = float(np.clip(0.65 * back_axilla_w + 0.35 * (0.88 * shoulder_width), 30.0, 54.0))

    shoulder_slope = _safe_mean(
        [
            measure_shoulder_slope_cm(front, neck_width, shoulder_width),
            measure_shoulder_slope_cm(back, neck_width, shoulder_width),
        ],
        fallback=4.5,
    )

    # 3. Torso Widths, Depths & Circumferences
    uc_w = 0.5 * (
        slice_torso_width_cm(front, _torso_level_y(front, 0.15), clamp_to_axilla=True, axilla_expand=1.08)
        + slice_torso_width_cm(back, _torso_level_y(back, 0.15), clamp_to_axilla=True, axilla_expand=1.08)
    )
    uc_d, _ = _bound_depth(slice_full_span_cm(side, _torso_level_y(side, 0.15)), uc_w, 0.55, 0.85)
    upper_chest = _ramanujan_circumference(uc_w, uc_d, shape_factor=1.02)

    chest_w = 0.5 * (
        slice_torso_width_cm(front, _torso_level_y(front, 0.27), clamp_to_axilla=True, axilla_expand=1.05)
        + slice_torso_width_cm(back, _torso_level_y(back, 0.27), clamp_to_axilla=True, axilla_expand=1.05)
    )
    chest_depth, chest_clamped = _bound_depth(slice_full_span_cm(side, _torso_level_y(side, 0.27)), chest_w, 0.56, 0.88)
    chest_circ = _ramanujan_circumference(chest_w, chest_depth, shape_factor=1.035)

    waist_w = 0.5 * (
        slice_torso_width_cm(front, _torso_level_y(front, 0.66), clamp_to_axilla=True, axilla_expand=1.15)
        + slice_torso_width_cm(back, _torso_level_y(back, 0.66), clamp_to_axilla=True, axilla_expand=1.15)
    )
    waist_depth, waist_clamped = _bound_depth(slice_full_span_cm(side, _torso_level_y(side, 0.66)), waist_w, 0.58, 0.95)
    waist_circ = _ramanujan_circumference(waist_w, waist_depth, shape_factor=1.015)

    stomach_w = 0.5 * (
        slice_torso_width_cm(front, _torso_level_y(front, 0.82), clamp_to_axilla=True, axilla_expand=1.20)
        + slice_torso_width_cm(back, _torso_level_y(back, 0.82), clamp_to_axilla=True, axilla_expand=1.20)
    )
    stomach_d, _ = _bound_depth(slice_full_span_cm(side, _torso_level_y(side, 0.82)), stomach_w, 0.60, 0.98)
    stomach_circ = _ramanujan_circumference(stomach_w, stomach_d, shape_factor=1.015)

    hip_w = 0.5 * (
        slice_torso_width_cm(front, _torso_level_y(front, 1.08), clamp_to_axilla=False)
        + slice_torso_width_cm(back, _torso_level_y(back, 1.08), clamp_to_axilla=False)
    )
    hip_d, _ = _bound_depth(slice_full_span_cm(side, _torso_level_y(side, 1.08)), hip_w, 0.58, 0.92)
    hip_circ = _ramanujan_circumference(hip_w, hip_d, shape_factor=1.025)

    if chest_clamped or waist_clamped or neck_clamped:
        warnings.append("Side profile depth required outlier clamping (arms or loose clothing may have overlapped torso).")

    # 4. Torso Lengths
    front_hps_y = front_neck_y + 0.35 * max(_torso_level_y(front, 0.0) - front_neck_y, 0.0)
    front_vertical_cm = max((_torso_level_y(front, 0.68) - front_hps_y) * front.cm_per_px, 30.0)
    front_length = front_vertical_cm + 0.14 * max(chest_depth - waist_depth * 0.85, 0.0) + 1.2

    back_c7_y = back_neck_y + 0.45 * max(_torso_level_y(back, 0.0) - back_neck_y, 0.0)
    back_length = max((_torso_level_y(back, 0.68) - back_c7_y) * back.cm_per_px, 30.0) + 1.0

    shirt_length = max((_torso_level_y(front, 1.14) - front_hps_y) * front.cm_per_px, 55.0) + 1.5

    # 5. Sleeves & Arms
    arm_lengths: list[float] = []
    for sil in (front, back):
        acromion_pad = 0.11 * shoulder_width + 1.5
        arm_lengths.append(_dist_cm(sil, LEFT_SHOULDER, LEFT_ELBOW) + _dist_cm(sil, LEFT_ELBOW, LEFT_WRIST) + acromion_pad)
        arm_lengths.append(_dist_cm(sil, RIGHT_SHOULDER, RIGHT_ELBOW) + _dist_cm(sil, RIGHT_ELBOW, RIGHT_WRIST) + acromion_pad)
    sleeve_length = float(np.clip(np.median(arm_lengths), 48.0, 76.0))

    def _avg_arm_circ(start_l: int, end_l: int, start_r: int, end_r: int, frac: float, factor: float, fallback: float) -> float:
        samples = [
            measure_limb_diameter_cm(front, start_l, end_l, frac),
            measure_limb_diameter_cm(front, start_r, end_r, frac),
            measure_limb_diameter_cm(back, start_l, end_l, frac),
            measure_limb_diameter_cm(back, start_r, end_r, frac),
        ]
        diam = _safe_mean(samples, fallback=fallback / math.pi)
        return diam * math.pi * factor

    upper_arm_circ = float(np.clip(_avg_arm_circ(LEFT_SHOULDER, LEFT_ELBOW, RIGHT_SHOULDER, RIGHT_ELBOW, 0.28, 1.02, 34.0), 22.0, 52.0))
    bicep_circ = float(np.clip(_avg_arm_circ(LEFT_SHOULDER, LEFT_ELBOW, RIGHT_SHOULDER, RIGHT_ELBOW, 0.50, 1.00, 32.0), 21.0, 50.0))
    elbow_circ = float(np.clip(_avg_arm_circ(LEFT_SHOULDER, LEFT_ELBOW, RIGHT_SHOULDER, RIGHT_ELBOW, 0.92, 0.99, 27.5), 19.0, 42.0))
    forearm_circ = float(np.clip(_avg_arm_circ(LEFT_ELBOW, LEFT_WRIST, RIGHT_ELBOW, RIGHT_WRIST, 0.28, 0.99, 27.0), 18.0, 40.0))
    wrist_circ = float(np.clip(_avg_arm_circ(LEFT_ELBOW, LEFT_WRIST, RIGHT_ELBOW, RIGHT_WRIST, 0.90, 0.96, 17.0), 13.0, 24.0))

    scye_vert_f = max((front.axilla_y - _torso_level_y(front, -0.04)) * front.cm_per_px, 14.0)
    scye_vert_b = max((back.axilla_y - _torso_level_y(back, -0.04)) * back.cm_per_px, 14.0)
    scye_vert = float(np.clip(0.5 * (scye_vert_f + scye_vert_b) + 2.0, 15.0, 26.0))
    scye_ap = float(np.clip(0.58 * chest_depth, 10.5, 20.0))
    armhole_circ = float(np.clip(_ramanujan_circumference(scye_vert, scye_ap, shape_factor=1.03), 38.0, 64.0))

    measurements = {
        "neck_circumference": _make_value("neck_circumference", neck_circ, 1.0, base_conf, "collar_and_shoulders", calibration),
        "shoulder_width": _make_value("shoulder_width", shoulder_width, 1.2, base_conf, "collar_and_shoulders", calibration),
        "chest_circumference": _make_value("chest_circumference", chest_circ, 1.8, base_conf, "torso", calibration),
        "upper_chest": _make_value("upper_chest", upper_chest, 1.8, base_conf - 0.02, "torso", calibration),
        "waist_circumference": _make_value("waist_circumference", waist_circ, 1.8, base_conf, "torso", calibration),
        "stomach_circumference": _make_value("stomach_circumference", stomach_circ, 1.9, base_conf - 0.02, "torso", calibration),
        "hip_circumference": _make_value("hip_circumference", hip_circ, 2.0, base_conf - 0.02, "torso", calibration),
        "back_width": _make_value("back_width", back_width, 1.3, base_conf, "collar_and_shoulders", calibration),
        "front_length": _make_value("front_length", front_length, 1.4, base_conf, "lengths", calibration),
        "back_length": _make_value("back_length", back_length, 1.4, base_conf, "lengths", calibration),
        "shirt_length": _make_value("shirt_length", shirt_length, 1.6, base_conf, "lengths", calibration),
        "sleeve_length": _make_value("sleeve_length", sleeve_length, 1.5, base_conf, "sleeves_and_arms", calibration),
        "bicep_circumference": _make_value("bicep_circumference", bicep_circ, 1.3, base_conf - 0.03, "sleeves_and_arms", calibration),
        "upper_arm_circumference": _make_value("upper_arm_circumference", upper_arm_circ, 1.4, base_conf - 0.04, "sleeves_and_arms", calibration),
        "elbow_circumference": _make_value("elbow_circumference", elbow_circ, 1.2, base_conf - 0.03, "sleeves_and_arms", calibration),
        "forearm_circumference": _make_value("forearm_circumference", forearm_circ, 1.2, base_conf - 0.03, "sleeves_and_arms", calibration),
        "wrist_circumference": _make_value("wrist_circumference", wrist_circ, 0.9, base_conf - 0.02, "sleeves_and_arms", calibration),
        "armhole_circumference": _make_value("armhole_circumference", armhole_circ, 1.8, base_conf - 0.05, "sleeves_and_arms", calibration),
        "neck_width": _make_value("neck_width", neck_width, 0.6, base_conf, "collar_and_shoulders", calibration),
        "neck_depth": _make_value("neck_depth", neck_depth, 0.7, base_conf - 0.02, "collar_and_shoulders", calibration),
        "shoulder_slope": _make_value("shoulder_slope", shoulder_slope, 0.7, base_conf - 0.04, "collar_and_shoulders", calibration),
        "chest_depth": _make_value("chest_depth", chest_depth, 0.9, base_conf, "torso", calibration),
        "waist_depth": _make_value("waist_depth", waist_depth, 0.9, base_conf, "torso", calibration),
    }

    if not calibration:
        warnings.append(
            "Uncalibrated geometric baseline active; run Sprint 4 tailor-tape calibration to lock sub-centimetre accuracy."
        )

    return measurements, warnings