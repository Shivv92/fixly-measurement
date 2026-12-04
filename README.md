# Fixly AI Body Measurement Engine

A privacy-first FastAPI foundation for validating three RGB body photographs and integrating a scientifically calibrated 3D body-measurement model.

## Important accuracy note

Ordinary RGB photographs cannot guarantee exact body measurements. Circumferences, depth, occlusion, loose clothing, perspective, and pose introduce uncertainty. This project deliberately **rejects** invalid images and returns no measurements until a calibrated `MeasurementProvider` is fitted and validated against consented tailor-measurement ground truth. It never substitutes body-proportion guesses for measured results.

## What is implemented

- `GET /health` service check.
- `POST /validate-images` checks image decoding, resolution, and (when MediaPipe is available) full-body pose visibility and expected front/side/back orientation.
- `POST /measure` validates inputs then calls a plug-in measurement provider.
- Temporary upload files are not persisted.
- A model-independent measurement schema covering the requested measurements.
- A strict high-accuracy capture gate: depth capture, a 100 mm+ calibration marker, a 250 cm (±25 cm) camera distance, fitted clothing, a neutral pose, and at least two scans.
- OpenCV checkerboard calibration, ArUco marker detection, image-blur/exposure checks, and geometry-verified feature-overlap checks.
- A real COLMAP command-line reconstruction runner that returns an error instead of fabricating a point cloud when COLMAP is unavailable or reconstruction fails.
- Accuracy metrics (MAE, RMSE, maximum error, MAPE, pass rate), calibrated visual-odometry tracking checks, AprilTag support, depth/RGB sensor selection, uncertainty-aware sensor fusion, Open3D point-cloud cleanup, a browser scan-quality screen, and iOS ARKit capture source.
- Android ARCore capture source that supports regular RGB devices and records depth availability on compatible phones.
- Tests for health and invalid image handling.

## Install and run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the API documentation.

Both upload endpoints require a `capture_protocol` multipart text field containing JSON, for example:

```json
{"depth_capture": true, "calibration_marker_mm": 100, "camera_distance_cm": 250, "fitted_clothing": true, "neutral_pose": true, "scan_repetitions": 2}
```

## Current limitation

The supplied provider is intentionally unavailable. Install a licensed, calibrated 3D reconstruction model and implement `MeasurementProvider.estimate()` in `app/services/measurement_provider.py`. The provider must return an uncertainty per measurement and reject cases outside its validation envelope.

## Validation plan before commercial use

1. Collect consented front, side, and back captures with documented camera distance, clothing, pose, and lighting protocols.
2. Collect independent professional-tailer measurements using a written measurement protocol.
3. Split by participant, not image, into training, tuning, and held-out test groups.
4. Report MAE, RMSE, MAPE, bias, 95% confidence intervals, repeatability, and failure/rejection rate for every measurement and body-type/camera subgroup.
5. Establish acceptance thresholds per garment use case and only enable measurements that pass them.

SMPL and related models may require a commercial licence. Confirm licensing and consent/privacy obligations before using any model or dataset.

## Universal RGB scan workflow

1. Calibrate every phone camera mode with 10+ checkerboard photographs and reject calibration RMS error over 1 pixel.
2. Capture a guided sequence of 40–80 overlapping images around a still subject or object; front/side/back alone is insufficient for photogrammetry.
3. Keep a printed, known-size ArUco marker visible. Without it, the absolute centimetre scale is unverified.
4. Call `POST /validate-scan-quality`; only submit accepted sequences to reconstruction.
5. Install [COLMAP](https://colmap.github.io/) separately and make `colmap` available on the server's PATH before calling the reconstruction module.

## API workflow

- `POST /calibrate-camera`: upload 10+ checkerboard photographs and the board's internal-corner dimensions and square size.
- `POST /estimate-motion`: supply a calibration matrix and two consecutive images to verify camera tracking.
- `POST /validate-scan-quality`: check a front/side/back sample for blur, exposure, marker visibility, and visual overlap.
- `POST /reconstruct-scan`: upload 20+ overlapping frames; it runs a temporary COLMAP job and deletes the captured inputs after responding.
- `POST /validate-reconstruction-sequence`: reject scans with weak consecutive overlap, blur, poor lighting, or insufficient frame count.
- `POST /validate-marker-scale`: verify a known-size ArUco marker's calibrated pose and reprojection error before using it for real-world scale.
- `POST /validate-accuracy`: compare independent, held-out engine results to professional reference measurements.

`/reconstruct-scan` intentionally does not return centimetre measurements. A verified reference-marker scale and calibrated camera must be applied to the reconstructed geometry before this is permitted.

The current FastAPI server provides the engine and does not include an iPhone capture app. A native iOS client is needed for live camera-capability detection, IMU data, and guided live capture.

## What must happen outside this codebase

The app source under `ios/` needs Xcode on a Mac to be built and signed for an iPhone. Install COLMAP separately for reconstruction and Open3D (`pip install open3d`) for point-cloud cleanup. A 99% accuracy claim requires a held-out validation study based on independently collected professional measurements; use the `accuracy_validation` module to calculate the report and do not claim the target before the study passes.

Android capture source is in `android/FixlyCapture`. It needs Android Studio plus ARCore in a host Android app. It uses RGB scanning on every supported camera phone and only marks a capture as depth-enhanced when ARCore reports depth support.
