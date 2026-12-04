"""Non-persistent validation of uploaded RGB body photographs."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

from PIL import Image, UnidentifiedImageError

from app.models import ValidationResult, View

MIN_WIDTH = 720
MIN_HEIGHT = 1_000


@dataclass(frozen=True)
class DecodedImage:
    image: Image.Image
    width: int
    height: int


def decode_image(contents: bytes) -> DecodedImage:
    """Decode an upload in memory and reject non-images or decompression bombs."""
    try:
        image = Image.open(BytesIO(contents))
        image.verify()
        decoded = Image.open(BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ValueError("Upload is not a readable RGB image.") from error
    return DecodedImage(image=decoded, width=decoded.width, height=decoded.height)


def validate_image(contents: bytes, view: View) -> ValidationResult:
    """Perform deterministic baseline checks without storing the photograph."""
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
        warnings.append(f"Use at least {MIN_WIDTH}×{MIN_HEIGHT} pixels.")
    if not portrait:
        warnings.append("Use a portrait-oriented, full-body image.")

    # Pose/orientation checks belong here after a model is selected. They must not be faked
    # from proportions alone; return an explicit warning until that model is installed.
    warnings.append("Pose and orientation model is not configured; image needs model verification.")
    return ValidationResult(
        view=view,
        accepted=False,
        checks={
            "readable_image": True,
            "sufficient_resolution": sufficient_resolution,
            "portrait_orientation": portrait,
            "full_body_visible": False,
            "expected_view_verified": False,
        },
        warnings=warnings,
    )
