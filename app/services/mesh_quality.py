"""Open3D point-cloud cleanup and mesh completeness assessment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PointCloudReport:
    points_before_cleanup: int
    points_after_cleanup: int
    bounding_box_extent_mm: list[float]


def assess_point_cloud(path: Path) -> PointCloudReport:
    """Remove statistical outliers and return observed geometry extent; never fill gaps."""
    try:
        import open3d as o3d
    except ImportError as error:
        raise RuntimeError("Open3D is required for mesh and point-cloud processing.") from error
    cloud = o3d.io.read_point_cloud(str(path))
    before = len(cloud.points)
    if before == 0:
        raise ValueError("The reconstruction point cloud is empty.")
    cleaned, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    box = cleaned.get_axis_aligned_bounding_box()
    return PointCloudReport(before, len(cleaned.points), box.get_extent().tolist())
