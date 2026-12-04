"""Privacy-safe orchestration for a real COLMAP scan job."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from app.services.mesh_quality import assess_point_cloud
from app.services.photogrammetry import reconstruct


def reconstruct_temporary_scan(images: list[bytes]) -> dict[str, object]:
    """Reconstruct transient uploads and return only geometry statistics, not customer images.

    Absolute centimetre measurements remain unavailable until calibrated scale is applied to
    the reconstruction. This function deliberately reports only observed point-cloud geometry.
    """
    if len(images) < 20:
        raise ValueError("At least 20 overlapping images are required for a reconstruction scan.")
    with TemporaryDirectory(prefix="fixly-scan-") as temporary:
        workspace = Path(temporary)
        source = workspace / "images"
        source.mkdir()
        for index, image in enumerate(images):
            (source / f"frame-{index:03d}.jpg").write_bytes(image)
        cloud_path = reconstruct(source, workspace)
        report = assess_point_cloud(cloud_path)
        return {
            "status": "reconstructed_unscaled",
            "point_cloud": report,
            "warning": (
                "Reconstruction is complete, but centimetre measurements are blocked until "
                "a calibrated camera and verified reference-marker scale are applied."
            ),
        }
