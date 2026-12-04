"""Shared image-decoding helpers for OpenCV-based scan quality checks."""

from __future__ import annotations

import cv2
import numpy as np


def decode_bgr(contents: bytes) -> np.ndarray:
    """Decode an uploaded image without persisting it to disk."""
    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Upload is not a readable image.")
    return image
