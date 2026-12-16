"""API contract tests for Fixly AI Body Measurement Engine."""

from io import BytesIO
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.models import MeasurementValue, ValidationResult, View

client = TestClient(app)


def _make_portrait_jpeg(width: int = 720, height: int = 1280) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(180, 180, 180)).save(buf, format="JPEG")
    return buf.getvalue()


def test_health() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_scan_screen_serves_html() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "FIXLY AI MEASUREMENT" in res.text


def test_validate_images_rejects_blank_frames() -> None:
    img = _make_portrait_jpeg()
    files = {
        "front": ("front.jpg", img, "image/jpeg"),
        "side": ("side.jpg", img, "image/jpeg"),
        "back": ("back.jpg", img, "image/jpeg"),
    }
    res = client.post("/validate-images", files=files)
    assert res.status_code == 200
    body = res.json()
    assert body["suitable"] is False
    assert body["capture_protocol"]["accepted"] is True
    assert len(body["images"]) == 3


def test_measure_returns_23_measurements_when_validation_passes() -> None:
    img = _make_portrait_jpeg()
    files = {
        "front": ("front.jpg", img, "image/jpeg"),
        "side": ("side.jpg", img, "image/jpeg"),
        "back": ("back.jpg", img, "image/jpeg"),
    }

    fake_validation = lambda _b, view: ValidationResult(
        view=view,
        accepted=True,
        checks={"readable_image": True, "full_body_visible": True, "expected_view_verified": True},
    )
    fake_metrics = {
        f"metric_{i}": MeasurementValue(value_cm=40.0 + i, uncertainty_cm=1.0, confidence=0.9, category="torso")
        for i in range(23)
    }

    with (
        patch("app.main.validate_image", side_effect=fake_validation),
        patch("app.main.provider.estimate", return_value=fake_metrics),
    ):
        res = client.post("/measure", data={"height_cm": "175"}, files=files)

    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "completed"
    assert body["unit"] == "cm"
    assert len(body["measurements"]) == 23


def test_validate_accuracy_endpoint() -> None:
    res = client.post(
        "/validate-accuracy",
        data={
            "predicted_cm": "[98.5, 102.0, 95.4]",
            "reference_cm": "[98.0, 102.5, 95.0]",
            "tolerance_cm": "1.0",
        },
    )
    assert res.status_code == 200
    assert "report" in res.json()