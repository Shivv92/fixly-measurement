import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path.cwd()))

passed = 0
failed = 0

def ok(msg):
    global passed
    passed += 1
    print(f"  [PASS] {msg}")

def fail(msg):
    global failed
    failed += 1
    print(f"  [FAIL] {msg}")

print("================================================================")
print("WHIITE TERRAIN — CROSS-SYSTEM & CALIBRATION INTEGRATION AUDIT")
print("================================================================")

# 1. Core Technology Stack Health
print("\n[1/5] Core CV / ML / Web Technologies")
for mod_name in ["fastapi", "cv2", "mediapipe", "numpy", "PIL", "pydantic"]:
    try:
        mod = __import__(mod_name)
        ver = getattr(mod, "__version__", "loaded")
        ok(f"{mod_name} ({ver})")
    except Exception as e:
        fail(f"{mod_name} import failed: {e}")

# 2. Subsystem Wiring & Signatures
print("\n[2/5] Subsystem Handoff & Signatures")
try:
    from app.main import app, apply_weight_constraint, measure
    from app.services.aruco_scale import detect_aruco_cm_per_px
    from app.services.pose_service import analyze_pose
    from app.services.image_validation import validate_image, MIN_WIDTH, MIN_HEIGHT
    from app.services.anthropometry import compute_shirt_measurements

    m_params = list(inspect.signature(measure).parameters.keys())
    for req in ["height_cm", "weight_kg", "clothing_fit", "body_build", "front", "side", "back"]:
        if req in m_params:
            ok(f"/measure accepts '{req}'")
        else:
            fail(f"/measure missing '{req}'")

    aw_params = list(inspect.signature(apply_weight_constraint).parameters.keys())
    if "validation" in aw_params:
        ok("apply_weight_constraint() wired for pose-quality adaptive fusion")
    else:
        fail("apply_weight_constraint() missing 'validation' parameter")

    if MIN_WIDTH <= 600 and MIN_HEIGHT <= 1000:
        ok(f"20:9 mobile framing thresholds safe ({MIN_WIDTH}x{MIN_HEIGHT})")
    else:
        fail(f"Thresholds too strict for 20:9 phones ({MIN_WIDTH}x{MIN_HEIGHT})")
except Exception as e:
    fail(f"Subsystem import/wiring error: {e}")

# 3. Calibration Profile <-> Physics Fusion Alignment
print("\n[3/5] Calibration Profile & Pose-Quality Fusion Sync")
try:
    cal_path = Path("app/calibration_profile.json")
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    ok(f"Loaded {len(cal)} calibrated metrics from calibration_profile.json")

    def make_sample(chest=112.0, waist=98.0, shoulder=49.0):
        keys = [
            "chest_circumference", "upper_chest", "waist_circumference",
            "stomach_circumference", "hip_circumference", "neck_circumference",
            "bicep_circumference", "upper_arm_circumference", "elbow_circumference",
            "forearm_circumference", "wrist_circumference", "armhole_circumference",
            "shoulder_width", "back_width", "sleeve_length", "shirt_length",
            "back_length", "front_length", "chest_depth", "waist_depth", "neck_width"
        ]
        m = {k: SimpleNamespace(value_cm=40.0) for k in keys}
        m["chest_circumference"].value_cm = chest
        m["waist_circumference"].value_cm = waist
        m["shoulder_width"].value_cm = shoulder
        m["wrist_circumference"].value_cm = 12.0  # test collapsed wrist recovery
        return m

    good_val = SimpleNamespace(images=[
        SimpleNamespace(view="front", checks={"arms_clear_of_torso": True}, metrics={"shoulder_tilt_deg": 1.0, "spine_lean_deg": 1.5}),
        SimpleNamespace(view="side",  checks={"arms_clear_of_torso": True}, metrics={"shoulder_to_torso_ratio": 0.22, "spine_lean_deg": 1.5}),
        SimpleNamespace(view="back",  checks={"arms_clear_of_torso": True}, metrics={"shoulder_tilt_deg": 1.0, "spine_lean_deg": 1.5}),
    ])
    bad_val = SimpleNamespace(images=[
        SimpleNamespace(view="front", checks={"arms_clear_of_torso": False}, metrics={"shoulder_tilt_deg": 6.5, "spine_lean_deg": 7.0}),
        SimpleNamespace(view="side",  checks={"arms_clear_of_torso": True},  metrics={"shoulder_to_torso_ratio": 0.38, "spine_lean_deg": 7.0}),
        SimpleNamespace(view="back",  checks={"arms_clear_of_torso": False}, metrics={"shoulder_tilt_deg": 6.5, "spine_lean_deg": 7.0}),
    ])

    m_good = make_sample(chest=115.0)
    m_bad  = make_sample(chest=115.0)
    apply_weight_constraint(m_good, 174.0, 72.0, "regular", "average", validation=good_val)
    apply_weight_constraint(m_bad,  174.0, 72.0, "regular", "average", validation=bad_val)

    if m_bad["chest_circumference"].value_cm < m_good["chest_circumference"].value_cm:
        ok(f"Bad-pose spike damped properly (good={m_good['chest_circumference'].value_cm} cm vs bad={m_bad['chest_circumference'].value_cm} cm)")
    else:
        fail(f"Bad-pose damping did not trigger (good={m_good['chest_circumference'].value_cm}, bad={m_bad['chest_circumference'].value_cm})")

    if m_good["wrist_circumference"].value_cm >= 15.0:
        ok(f"Collapsed wrist auto-recovered ({m_good['wrist_circumference'].value_cm} cm)")
    else:
        fail(f"Collapsed wrist not recovered ({m_good['wrist_circumference'].value_cm} cm)")
except Exception as e:
    fail(f"Calibration/fusion test failed: {e}")

# 4. Cross-Metric Monotonicity & Anatomical Guards
print("\n[4/5] Cross-Metric Monotonicity & Anatomical Guards")
try:
    prev_chest = 0.0
    mono_ok = True
    for w in [55.0, 65.0, 75.0, 85.0, 95.0]:
        m = make_sample(chest=95.0, waist=85.0)
        apply_weight_constraint(m, 175.0, w, "regular", "average")
        c = m["chest_circumference"].value_cm
        if c <= prev_chest:
            mono_ok = False
        prev_chest = c
    if mono_ok:
        ok("Weight-to-chest scaling is strictly monotonic (55kg -> 95kg)")
    else:
        fail("Weight-to-chest scaling broke monotonicity")
except Exception as e:
    fail(f"Monotonicity check failed: {e}")

# 5. Live FastAPI Endpoint & Guardrail Check
print("\n[5/5] FastAPI Runtime & Guardrails")
try:
    from fastapi.testclient import TestClient
    client = TestClient(app)

    r_health = client.get("/health")
    h_json = r_health.json()
    if r_health.status_code == 200 and h_json.get("status") == "ok":
        ok(f"GET /health -> 200 {h_json}")
    else:
        fail(f"GET /health unexpected response: {r_health.status_code} {h_json}")

    # Test 413 oversized upload guard (13MB dummy payload)
    big = b"\x00" * (13 * 1024 * 1024)
    r_big = client.post(
        "/measure",
        data={"height_cm": "175", "weight_kg": "72", "clothing_fit": "regular", "body_build": "average"},
        files={
            "front": ("f.jpg", big, "image/jpeg"),
            "side":  ("s.jpg", b"123", "image/jpeg"),
            "back":  ("b.jpg", b"123", "image/jpeg"),
        },
    )
    if r_big.status_code == 413:
        ok("Oversized photo cleanly rejected with HTTP 413 (no OOM crash)")
    else:
        fail(f"Oversized photo returned {r_big.status_code} instead of 413")
except Exception as e:
    fail(f"FastAPI runtime check failed: {e}")

print("\n================================================================")
print(f"CROSS-SYSTEM AUDIT RESULT: {passed} PASS | {failed} FAIL")
print("================================================================")
sys.exit(1 if failed else 0)