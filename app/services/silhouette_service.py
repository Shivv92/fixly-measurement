"""Silhouette cleaning, cm/pixel scale locking, and arm-excluded anthropometric slicing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from app.services.pose_service import LandmarkPoint, PoseAnalysis

NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
LEFT_HEEL = 29
RIGHT_HEEL = 30


@dataclass(frozen=True)
class ViewSilhouette:
    mask: np.ndarray
    width_px: int
    height_px: int
    landmarks_px: list[tuple[float, float, float]]
    y_top: float
    y_bottom: float
    body_height_px: float
    cm_per_px: float
    axilla_y: float
    axilla_left_x: float
    axilla_right_x: float
    axilla_gap_found: bool
    mask_quality: float


def _clean_binary_mask(raw_mask: np.ndarray | None, fallback_shape: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Threshold MediaPipe segmentation mask and retain the largest connected human contour."""
    if raw_mask is None or raw_mask.ndim != 2:
        return np.zeros(fallback_shape, dtype=np.uint8), 0.0

    binary = (raw_mask >= 0.5).astype(np.uint8) * 255
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(binary), 0.0

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest_area = float(stats[largest_label, cv2.CC_STAT_AREA])
    total_fg = float(np.count_nonzero(binary))
    clean = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    cohesion = min(1.0, largest_area / max(total_fg, 1.0))
    return clean, cohesion


def _landmarks_to_mask_px(landmarks: list[LandmarkPoint], w: int, h: int) -> list[tuple[float, float, float]]:
    return [(lm.x * w, lm.y * h, lm.visibility) for lm in landmarks]


def _estimate_vertical_bounds(
    mask: np.ndarray, lms_px: list[tuple[float, float, float]]
) -> tuple[float, float]:
    ys = np.where(mask > 0)[0]
    if ys.size < 100:
        raise ValueError("Unable to extract a clean full-body silhouette from the uploaded image.")

    mask_top = float(ys.min())
    mask_bottom = float(ys.max())
    raw_span = max(mask_bottom - mask_top, 1.0)

    eye_y = 0.5 * (lms_px[LEFT_EYE][1] + lms_px[RIGHT_EYE][1])
    heel_y = max(lms_px[LEFT_HEEL][1], lms_px[RIGHT_HEEL][1], lms_px[LEFT_ANKLE][1], lms_px[RIGHT_ANKLE][1])
    eye_to_sole = max(mask_bottom - eye_y, heel_y - eye_y, 1.0)
    max_plausible_crown_above_eye = 0.095 * eye_to_sole
    if (eye_y - mask_top) > max_plausible_crown_above_eye:
        adjusted_top = eye_y - 0.072 * eye_to_sole
    else:
        adjusted_top = mask_top

    if (mask_bottom - adjusted_top) < 0.25 * raw_span:
        adjusted_top = mask_top

    return adjusted_top, mask_bottom


def _torso_center_x(lms_px: list[tuple[float, float, float]], y: float) -> float:
    sh_x = 0.5 * (lms_px[LEFT_SHOULDER][0] + lms_px[RIGHT_SHOULDER][0])
    sh_y = 0.5 * (lms_px[LEFT_SHOULDER][1] + lms_px[RIGHT_SHOULDER][1])
    hip_x = 0.5 * (lms_px[LEFT_HIP][0] + lms_px[RIGHT_HIP][0])
    hip_y = 0.5 * (lms_px[LEFT_HIP][1] + lms_px[RIGHT_HIP][1])
    if abs(hip_y - sh_y) < 1e-3:
        return sh_x
    t = max(-0.4, min(1.3, (y - sh_y) / (hip_y - sh_y)))
    return sh_x + t * (hip_x - sh_x)


def _walk_row_from_center(mask: np.ndarray, y: int, x_center: int) -> tuple[int, int, bool, bool]:
    """Walk left and right from x_center until hitting background; detect if an arm exists beyond the gap."""
    h, w = mask.shape
    y = int(np.clip(y, 0, h - 1))
    xc = int(np.clip(x_center, 0, w - 1))
    row = mask[y]

    if row[xc] == 0:
        found = False
        for offset in range(1, 20):
            if xc - offset >= 0 and row[xc - offset] > 0:
                xc = xc - offset
                found = True
                break
            if xc + offset < w and row[xc + offset] > 0:
                xc = xc + offset
                found = True
                break
        if not found:
            return xc, xc, False, False

    xl = xc
    while xl > 0 and row[xl - 1] > 0:
        xl -= 1

    xr = xc
    while xr < w - 1 and row[xr + 1] > 0:
        xr += 1

    left_has_arm = bool(np.any(row[max(0, xl - int(0.18 * w)) : max(0, xl - 2)] > 0))
    right_has_arm = bool(np.any(row[min(w, xr + 3) : min(w, xr + int(0.18 * w))] > 0))
    return xl, xr, left_has_arm, right_has_arm


def _locate_axilla(
    mask: np.ndarray, lms_px: list[tuple[float, float, float]], is_side: bool
) -> tuple[float, float, float, bool]:
    """Find the armpit row where the background gap between torso and arms opens up."""
    sh_y = 0.5 * (lms_px[LEFT_SHOULDER][1] + lms_px[RIGHT_SHOULDER][1])
    hip_y = 0.5 * (lms_px[LEFT_HIP][1] + lms_px[RIGHT_HIP][1])
    torso_h = max(hip_y - sh_y, 20.0)
    sh_span = abs(lms_px[LEFT_SHOULDER][0] - lms_px[RIGHT_SHOULDER][0])
    sh_mid_x = 0.5 * (lms_px[LEFT_SHOULDER][0] + lms_px[RIGHT_SHOULDER][0])

    default_y = sh_y + 0.24 * torso_h
    default_l = sh_mid_x - 0.56 * sh_span
    default_r = sh_mid_x + 0.56 * sh_span
    if is_side:
        return default_y, default_l, default_r, False

    y_start = int(round(sh_y + 0.14 * torso_h))
    y_end = int(round(sh_y + 0.52 * torso_h))
    for y in range(y_start, max(y_start + 1, y_end)):
        xc = int(round(_torso_center_x(lms_px, float(y))))
        xl, xr, l_arm, r_arm = _walk_row_from_center(mask, y, xc)
        if l_arm and r_arm and (xr - xl) >= 0.65 * sh_span:
            return float(y), float(xl), float(xr), True

    return default_y, default_l, default_r, False


def build_view_silhouette(pose: PoseAnalysis, height_cm: float, is_side: bool = False, cm_per_orig_px: float | None = None) -> ViewSilhouette:
    """Create a scaled, cleaned ViewSilhouette from a MediaPipe PoseAnalysis."""
    if not pose.landmarks_2d:
        raise ValueError("Pose landmarks are missing; cannot build body silhouette.")

    mask, cohesion = _clean_binary_mask(pose.segmentation_mask, (pose.image_height, pose.image_width))
    h, w = mask.shape
    lms_px = _landmarks_to_mask_px(pose.landmarks_2d, w, h)
    y_top, y_bottom = _estimate_vertical_bounds(mask, lms_px)
    body_height_px = max(y_bottom - y_top, 20.0)
    cm_per_px = (cm_per_orig_px * (pose.image_height / float(h))) if (cm_per_orig_px is not None and cm_per_orig_px > 0) else (height_cm / body_height_px)

    ax_y, ax_l, ax_r, gap_found = _locate_axilla(mask, lms_px, is_side=is_side)
    return ViewSilhouette(
        mask=mask,
        width_px=w,
        height_px=h,
        landmarks_px=lms_px,
        y_top=y_top,
        y_bottom=y_bottom,
        body_height_px=body_height_px,
        cm_per_px=cm_per_px,
        axilla_y=ax_y,
        axilla_left_x=ax_l,
        axilla_right_x=ax_r,
        axilla_gap_found=gap_found,
        mask_quality=cohesion,
    )


def slice_torso_width_cm(
    sil: ViewSilhouette,
    y_px: float,
    band_px: int = 4,
    clamp_to_axilla: bool = False,
    axilla_expand: float = 1.04,
) -> float:
    """Measure horizontal torso width in cm around y_px while excluding separated arms."""
    widths: list[float] = []
    sh_span = abs(sil.landmarks_px[LEFT_SHOULDER][0] - sil.landmarks_px[RIGHT_SHOULDER][0])
    ax_half_w = 0.5 * (sil.axilla_right_x - sil.axilla_left_x)
    max_half_w = max(ax_half_w * axilla_expand, 0.62 * sh_span)

    y_center = int(round(y_px))
    for dy in range(-band_px, band_px + 1):
        y = int(np.clip(y_center + dy, 0, sil.height_px - 1))
        xc = int(round(_torso_center_x(sil.landmarks_px, float(y))))
        xl, xr, _, _ = _walk_row_from_center(sil.mask, y, xc)
        if clamp_to_axilla:
            xl = max(xl, int(round(xc - max_half_w)))
            xr = min(xr, int(round(xc + max_half_w)))
        else:
            hard_cap = max_half_w * 1.25
            xl = max(xl, int(round(xc - hard_cap)))
            xr = min(xr, int(round(xc + hard_cap)))
        left_w = max(0.0, float(xc - xl))
        right_w = max(0.0, float(xr - xc))
        if left_w > 0 and right_w > 0:
            smaller = min(left_w, right_w)
            larger = max(left_w, right_w)
            if larger > smaller * 1.35:
                widths.append(2.0 * smaller)
            else:
                widths.append(left_w + right_w)

    if not widths:
        return max(ax_half_w * 2.0 * sil.cm_per_px, 10.0)
    return float(np.median(widths)) * sil.cm_per_px


def slice_full_span_cm(sil: ViewSilhouette, y_px: float, band_px: int = 4) -> float:
    """Measure full foreground horizontal span at y_px (ideal for side-view depths & neck)."""
    spans: list[float] = []
    y_center = int(round(y_px))
    for dy in range(-band_px, band_px + 1):
        y = int(np.clip(y_center + dy, 0, sil.height_px - 1))
        xs = np.where(sil.mask[y] > 0)[0]
        if xs.size >= 2:
            spans.append(float(xs[-1] - xs[0]))
    if not spans:
        return 8.0
    return float(np.median(spans)) * sil.cm_per_px


def slice_neck_width_cm(sil: ViewSilhouette, is_side: bool = False) -> tuple[float, float]:
    """Locate the narrowest neck band between chin/ears and shoulders; return (width_cm, neck_y_px)."""
    lms = sil.landmarks_px
    sh_y = 0.5 * (lms[LEFT_SHOULDER][1] + lms[RIGHT_SHOULDER][1])
    ear_y = 0.5 * (lms[LEFT_EAR][1] + lms[RIGHT_EAR][1])
    head_to_sh = max(sh_y - ear_y, 12.0)

    y_start = int(np.clip(round(ear_y + 0.35 * head_to_sh), 0, sil.height_px - 1))
    y_end = int(np.clip(round(sh_y - 0.12 * head_to_sh), y_start + 1, sil.height_px - 1))

    best_span = float("inf")
    best_y = float(0.5 * (y_start + y_end))
    neck_cx = 0.5 * (lms[LEFT_SHOULDER][0] + lms[RIGHT_SHOULDER][0])

    for y in range(y_start, y_end + 1):
        if is_side:
            xs = np.where(sil.mask[y] > 0)[0]
            if xs.size < 2:
                continue
            span = float(xs[-1] - xs[0])
        else:
            xl, xr, _, _ = _walk_row_from_center(sil.mask, y, int(round(neck_cx)))
            span = float(xr - xl)
            if span <= 4:
                continue
        if span < best_span:
            best_span = span
            best_y = float(y)

    if not math.isfinite(best_span):
        return 12.0, best_y
    return best_span * sil.cm_per_px, best_y


def measure_limb_diameter_cm(
    sil: ViewSilhouette, start_idx: int, end_idx: int, fraction: float
) -> float | None:
    """Measure arm diameter perpendicular to bone axis (start_idx -> end_idx) at given fraction."""
    p1 = sil.landmarks_px[start_idx]
    p2 = sil.landmarks_px[end_idx]
    if p1[2] < 0.35 or p2[2] < 0.35:
        return None

    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    bone_len = math.hypot(dx, dy)
    if bone_len < 12.0:
        return None

    nx = -dy / bone_len
    ny = dx / bone_len
    h, w = sil.mask.shape
    max_step = int(max(bone_len * 0.45, 30))

    diameters: list[float] = []
    for dt in (-0.04, 0.0, 0.04):
        t = min(max(fraction + dt, 0.05), 0.95)
        cx = p1[0] + t * dx
        cy = p1[1] + t * dy
        ix, iy = int(round(cx)), int(round(cy))
        if not (0 <= ix < w and 0 <= iy < h) or sil.mask[iy, ix] == 0:
            continue

        pos_dist = 0.0
        for s in range(1, max_step):
            px = int(round(cx + s * nx))
            py = int(round(cy + s * ny))
            if not (0 <= px < w and 0 <= py < h) or sil.mask[py, px] == 0:
                break
            pos_dist = float(s)

        neg_dist = 0.0
        for s in range(1, max_step):
            px = int(round(cx - s * nx))
            py = int(round(cy - s * ny))
            if not (0 <= px < w and 0 <= py < h) or sil.mask[py, px] == 0:
                break
            neg_dist = float(s)

        if pos_dist >= max_step - 1 and neg_dist >= max_step - 1:
            continue
        smaller = min(pos_dist, neg_dist)
        larger = max(pos_dist, neg_dist)
        if smaller > 0 and (larger >= max_step - 1 or larger > smaller * 1.45):
            total = 2.0 * smaller + 1.0
        else:
            total = pos_dist + neg_dist + 1.0
        if 3.0 <= total < bone_len * 0.95:
            diameters.append(total)

    if not diameters:
        return None
    return float(np.median(diameters)) * sil.cm_per_px


def measure_shoulder_slope_cm(sil: ViewSilhouette, neck_width_cm: float, shoulder_width_cm: float) -> float | None:
    """Measure vertical drop (cm) along the upper shoulder contour from neck base to acromion."""
    lms = sil.landmarks_px
    sh_mid_x = 0.5 * (lms[LEFT_SHOULDER][0] + lms[RIGHT_SHOULDER][0])
    sh_mid_y = 0.5 * (lms[LEFT_SHOULDER][1] + lms[RIGHT_SHOULDER][1])
    ear_y = 0.5 * (lms[LEFT_EAR][1] + lms[RIGHT_EAR][1])

    neck_base_y = ear_y + 0.55 * max(sh_mid_y - ear_y, 1.0)
    y_search_top = int(np.clip(round(neck_base_y), 0, sil.height_px - 2))
    y_search_bot = int(np.clip(round(sh_mid_y + 0.10 * sil.body_height_px), y_search_top + 1, sil.height_px - 1))

    hps_offset_px = max(0.62 * neck_width_cm / sil.cm_per_px, 6.0)
    acromion_offset_px = max(0.46 * shoulder_width_cm / sil.cm_per_px, hps_offset_px + 6.0)

    drops: list[float] = []
    for sign in (-1.0, 1.0):
        x_hps = int(np.clip(round(sh_mid_x + sign * hps_offset_px), 0, sil.width_px - 1))
        x_acr = int(np.clip(round(sh_mid_x + sign * acromion_offset_px), 0, sil.width_px - 1))
        col_hps = np.where(sil.mask[y_search_top:y_search_bot, x_hps] > 0)[0]
        col_acr = np.where(sil.mask[y_search_top:y_search_bot, x_acr] > 0)[0]
        if col_hps.size > 0 and col_acr.size > 0:
            drop_px = float(col_acr[0] - col_hps[0])
            if drop_px > 2.0:
                drops.append(drop_px * sil.cm_per_px)

    if not drops:
        return None
    return float(np.clip(np.mean(drops), 2.2, 8.0))