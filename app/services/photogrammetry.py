"""COLMAP command-line integration for actual SfM and dense reconstruction.

COLMAP is intentionally an external runtime dependency: it is too large and platform-specific
to bundle with this API. This module raises an error instead of simulating a reconstruction.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class ColmapUnavailable(RuntimeError):
    pass


def require_colmap() -> str:
    executable = shutil.which("colmap")
    if executable is None:
        raise ColmapUnavailable("COLMAP is not installed or not available on PATH.")
    return executable


def _run(arguments: list[str], workspace: Path) -> None:
    completed = subprocess.run(arguments, cwd=workspace, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip() or "Unknown COLMAP failure"
        raise RuntimeError(message)


def reconstruct(images_directory: Path, workspace: Path) -> Path:
    """Run sparse SfM and dense MVS. Returns a genuine fused point cloud path."""
    colmap = require_colmap()
    database = workspace / "database.db"
    sparse = workspace / "sparse"
    dense = workspace / "dense"
    sparse.mkdir(parents=True, exist_ok=True)
    _run([colmap, "feature_extractor", "--database_path", str(database), "--image_path", str(images_directory)], workspace)
    _run([colmap, "exhaustive_matcher", "--database_path", str(database)], workspace)
    _run([colmap, "mapper", "--database_path", str(database), "--image_path", str(images_directory), "--output_path", str(sparse)], workspace)
    models = sorted(path for path in sparse.iterdir() if path.is_dir())
    if not models:
        raise RuntimeError("COLMAP could not produce a sparse model; capture more overlapping images.")
    _run([colmap, "image_undistorter", "--image_path", str(images_directory), "--input_path", str(models[0]), "--output_path", str(dense), "--output_type", "COLMAP"], workspace)
    _run([colmap, "patch_match_stereo", "--workspace_path", str(dense)], workspace)
    output = dense / "fused.ply"
    _run([colmap, "stereo_fusion", "--workspace_path", str(dense), "--output_path", str(output)], workspace)
    if not output.is_file():
        raise RuntimeError("COLMAP did not produce a fused point cloud.")
    return output
