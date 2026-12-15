"""MediaPipe Tasks PoseLandmarker wrapper for 2D/3D landmarks and body segmentation."""

from __future__ import annotations

import os
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image

MODEL_FILENAME = "pose_landmarker_full.task"
MODEL_URLS = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task",
)
MAX_INFERENCE_DIM = 1280

_detector_lock = threading.Lock()
_detector_instance: mp_vision.PoseLandmarker | None = None


@dataclass(frozen=True)
class LandmarkPoint:
    x: float
    y: float
    z: float
    visibility: float
    presence: float


@dataclass(frozen=True)
class PoseAnalysis:
    num_poses: int
    landmarks_2d: list[LandmarkPoint]
    landmarks_3d: list[LandmarkPoint]
    segmentation_mask: np.ndarray | None
    image_width: int
    image_height: int


def _ensure_model_bytes() -> bytes:
    cache_dir = Path(os.getenv("FIXLY_MODEL_CACHE", tempfile.gettempdir())) / "fixly_models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_path = cache_dir / MODEL_FILENAME

    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path.read_bytes()

    last_error: Exception | None = None
    tmp_path = cache_dir / f"{MODEL_FILENAME}.part"
    for url in MODEL_URLS:
        try:
            urllib.request.urlretrieve(url, tmp_path)
            if tmp_path.stat().st_size > 1_000_000:
                tmp_path.replace(model_path)
                return model_path.read_bytes()
        except Exception as error:
            last_error = error
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Failed to download MediaPipe pose model: {last_error}")


def _get_detector() -> mp_vision.PoseLandmarker:
    global _detector_instance
    if _detector_instance is not None:
        return _detector_instance

    model_bytes = _ensure_model_bytes()
    options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_poses=2,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        output_segmentation_masks=True,
    )
    _detector_instance = mp_vision.PoseLandmarker.create_from_options(options)
    return _detector_instance


def analyze_pose(image: Image.Image) -> PoseAnalysis:
    """Run PoseLandmarker on an upright RGB PIL image and return landmarks + foreground mask."""
    width, height = image.size
    working = image
    if max(width, height) > MAX_INFERENCE_DIM:
        scale = MAX_INFERENCE_DIM / float(max(width, height))
        working = image.resize((int(width * scale), int(height * scale)), Image.Resampling.BILINEAR)

    rgb_array = np.ascontiguousarray(np.asarray(working, dtype=np.uint8))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_array)

    with _detector_lock:
        detector = _get_detector()
        result = detector.detect(mp_image)

    num_poses = len(result.pose_landmarks) if result.pose_landmarks else 0
    if num_poses == 0:
        return PoseAnalysis(
            num_poses=0,
            landmarks_2d=[],
            landmarks_3d=[],
            segmentation_mask=None,
            image_width=width,
            image_height=height,
        )

    landmarks_2d = [
        LandmarkPoint(
            x=float(lm.x),
            y=float(lm.y),
            z=float(lm.z),
            visibility=float(getattr(lm, "visibility", 0.0) or 0.0),
            presence=float(getattr(lm, "presence", 0.0) or 0.0),
        )
        for lm in result.pose_landmarks[0]
    ]
    landmarks_3d = [
        LandmarkPoint(
            x=float(lm.x),
            y=float(lm.y),
            z=float(lm.z),
            visibility=float(getattr(lm, "visibility", 0.0) or 0.0),
            presence=float(getattr(lm, "presence", 0.0) or 0.0),
        )
        for lm in (result.pose_world_landmarks[0] if result.pose_world_landmarks else [])
    ]

    mask: np.ndarray | None = None
    if result.segmentation_masks:
        mask = np.squeeze(np.array(result.segmentation_masks[0].numpy_view(), dtype=np.float32, copy=True))

    return PoseAnalysis(
        num_poses=num_poses,
        landmarks_2d=landmarks_2d,
        landmarks_3d=landmarks_3d,
        segmentation_mask=mask,
        image_width=width,
        image_height=height,
    )