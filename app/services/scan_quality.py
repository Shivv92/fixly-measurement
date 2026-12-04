"""Quality and overlap checks for real multi-view reconstruction input."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.services.vision import decode_bgr

MIN_SHARPNESS = 80.0
MIN_MEAN_BRIGHTNESS = 35.0
MAX_MEAN_BRIGHTNESS = 220.0
MIN_GOOD_MATCHES = 30


@dataclass(frozen=True)
class ImageQuality:
    accepted: bool
    sharpness: float
    brightness: float
    warnings: list[str]


@dataclass(frozen=True)
class SequenceQuality:
    accepted: bool
    image_count: int
    rejected_images: list[int]
    consecutive_matches: list[int]
    warnings: list[str]


def assess_image_quality(contents: bytes) -> ImageQuality:
    image = decode_bgr(contents)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    warnings: list[str] = []
    if sharpness < MIN_SHARPNESS:
        warnings.append("Image is blurry; hold the phone still and refocus.")
    if brightness < MIN_MEAN_BRIGHTNESS:
        warnings.append("Image is too dark; improve even lighting.")
    if brightness > MAX_MEAN_BRIGHTNESS:
        warnings.append("Image is overexposed; reduce direct glare.")
    return ImageQuality(not warnings, sharpness, brightness, warnings)


def feature_overlap(first: bytes, second: bytes) -> int:
    """Return geometry-verified ORB matches between two views."""
    first_gray = cv2.cvtColor(decode_bgr(first), cv2.COLOR_BGR2GRAY)
    second_gray = cv2.cvtColor(decode_bgr(second), cv2.COLOR_BGR2GRAY)
    detector = cv2.ORB_create(nfeatures=2_000)
    keypoints_a, descriptors_a = detector.detectAndCompute(first_gray, None)
    keypoints_b, descriptors_b = detector.detectAndCompute(second_gray, None)
    if descriptors_a is None or descriptors_b is None:
        return 0
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(descriptors_a, descriptors_b)
    if len(matches) < 8:
        return 0
    matches.sort(key=lambda item: item.distance)
    points_a = np.float32([keypoints_a[item.queryIdx].pt for item in matches])
    points_b = np.float32([keypoints_b[item.trainIdx].pt for item in matches])
    _, mask = cv2.findFundamentalMat(points_a, points_b, cv2.FM_RANSAC, 1.5, 0.99)
    return int(mask.sum()) if mask is not None else 0


def assess_reconstruction_sequence(images: list[bytes]) -> SequenceQuality:
    """Validate real capture coverage before expensive reconstruction is attempted."""
    if len(images) < 20:
        return SequenceQuality(False, len(images), [], [], ["Capture at least 20 overlapping images."])
    rejected = [index for index, image in enumerate(images) if not assess_image_quality(image).accepted]
    matches = [feature_overlap(images[index], images[index + 1]) for index in range(len(images) - 1)]
    warnings: list[str] = []
    if rejected:
        warnings.append(f"Retake {len(rejected)} blurry or poorly exposed frame(s).")
    weak_pairs = sum(match < MIN_GOOD_MATCHES for match in matches)
    if weak_pairs:
        warnings.append(f"{weak_pairs} consecutive frame pair(s) lack sufficient overlap.")
    return SequenceQuality(not warnings, len(images), rejected, matches, warnings)
