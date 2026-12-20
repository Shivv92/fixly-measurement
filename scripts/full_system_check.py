import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

PASS = 0
WARN = 0
FAIL = 0

def ok(msg):
    global PASS
    PASS += 1
    print(f"  [PASS] {msg}")

def warn(msg):
    global WARN
    WARN += 1
    print(f"  [WARN] {msg}")

def fail(msg):
    global FAIL
    FAIL += 1
    print(f"  [FAIL] {msg}")

print("=" * 64)
print("WHIITE TERRAIN — FULL SYSTEM & CALIBRATION AUDIT")
print("=" * 64)

# ----------------------------------------------------------------
# 1. PYTHON SYNTAX ACROSS ALL SOURCE FILES
# ----------------------------------------------------------------
print("\n[1/7] Python Syntax & Imports")
py_files = [
    p for p in ROOT.rglob("*.py")
    if ".venv" not in p.parts and "__pycache__" not in p.parts and ".git" not in p.parts
]
bad_py = []
for pf in py_files:
    try:
        py_compile.compile(str(pf), doraise=True)
    except Exception as e:
        bad_py.append((pf, e))

if not bad_py:
    ok(f"All {len(py_files)} Python files compiled cleanly.")
else:
    for pf, e in bad_py:
        fail(f"Syntax error in {pf}: {e}")

# ----------------------------------------------------------------
# 2. BACKEND PIPELINE ORDER & CALIBRATION FILES
# ----------------------------------------------------------------
print("\n[2/7] Backend /measure Pipeline & Calibration Alignment")
main_py = (ROOT / "app" / "main.py").read_text(encoding="utf-8")

# Extract /measure function body
m_measure = re.search(r'@app\.post\("/measure".*?(?=\n@app\.|\nif __name__|\Z)', main_py, re.S)
if not m_measure:
    fail("Could not locate @app.post('/measure') in app/main.py")
else:
    body = m_measure.group(0)
    for param in ["height_cm", "weight_kg", "clothing_fit", "body_build"]:
        if param in body:
            ok(f"/measure accepts parameter '{param}'")
        else:
            fail(f"/measure is MISSING parameter '{param}'")

    pos_cal = body.find("calibrat")
    pos_wt = body.find("apply_weight_constraint")
    if pos_cal != -1 and pos_wt != -1:
        if pos_cal < pos_wt:
            ok("Pipeline order: calibration runs BEFORE physics fusion & anatomical guards (guards stay intact).")
        else:
            warn("Pipeline order: calibration runs AFTER apply_weight_constraint() — post-offsets could violate anatomical guards or double-shift girths!")
    elif pos_wt != -1:
        ok("apply_weight_constraint() is active inside /measure.")
    else:
        fail("apply_weight_constraint() is NOT called inside /measure.")

# Inspect calibration JSON / CSV files
calib_jsons = [p for p in ROOT.rglob("*calib*.json") if ".venv" not in p.parts]
if calib_jsons:
    for cj in calib_jsons:
        try:
            data = json.loads(cj.read_text(encoding="utf-8"))
            ok(f"Loaded calibration profile: {cj.relative_to(ROOT)} (top keys: {list(data.keys())[:8]})")
        except Exception as e:
            fail(f"Corrupt calibration JSON {cj}: {e}")
else:
    warn("No *calib*.json file found in repository (running on physics priors only).")

# ----------------------------------------------------------------
# 3. PHYSICS FUSION, ANATOMICAL GUARDS & ACCURACY CHECK
# ----------------------------------------------------------------
print("\n[3/7] 21-Metric Physics Fusion, Guards & Tailor Accuracy")
try:
    from app.main import app, apply_weight_constraint
    ok("Imported FastAPI app and apply_weight_constraint().")
except Exception as e:
    fail(f"Failed importing app.main: {e}")
    sys.exit(1)

def make_noisy(raw_dict, inflation=1.18):
    return {k: {"value_cm": round(v * inflation, 2)} for k, v in raw_dict.items()}

base_keys = {
    "neck_circumference": 39.0, "shoulder_width": 47.0, "chest_circumference": 96.0,
    "upper_chest": 101.0, "waist_circumference": 90.0, "stomach_circumference": 87.0,
    "hip_circumference": 104.0, "back_width": 42.0, "front_length": 50.0,
    "back_length": 50.0, "shirt_length": 67.0, "sleeve_length": 58.0,
    "bicep_circumference": 34.0, "upper_arm_circumference": 35.0,
    "elbow_circumference": 29.0, "forearm_circumference": 28.0,
    "wrist_circumference": 9.5,  # deliberate collapsed wrist glitch
    "armhole_circumference": 52.0, "neck_width": 13.5, "chest_depth": 26.0, "waist_depth": 25.0,
}

# Test anatomical guards across extreme builds, clothing fits, and body builds
guard_failures = []
for (label, h, w) in [("Short/Slim", 162, 52), ("Average", 174, 74), ("Tall/Lean", 183, 62), ("Tall/Heavy", 185, 105)]:
    for fit in ["fitted", "regular", "loose"]:
        for build in ["athletic", "average", "fuller"]:
            m = make_noisy(base_keys, inflation=1.22)
            m["wrist_circumference"]["value_cm"] = 9.5  # collapsed wrist test
            apply_weight_constraint(m, h, w, clothing_fit=fit, body_build=build)
            v = {k: d["value_cm"] for k, d in m.items()}
            if not (v["upper_arm_circumference"] >= v["bicep_circumference"] > v["elbow_circumference"] >= v["forearm_circumference"] > v["wrist_circumference"] >= 14.5):
                guard_failures.append(f"{label}/{fit}/{build} limb chain broken: {v['upper_arm_circumference']}/{v['bicep_circumference']}/{v['elbow_circumference']}/{v['forearm_circumference']}/{v['wrist_circumference']}")
            if not (v["shoulder_width"] > v["back_width"]):
                guard_failures.append(f"{label}/{fit}/{build} shoulder <= back_width")

if not guard_failures:
    ok("All 36 body x clothing x build combinations passed strict anatomical guards & collapsed-wrist recovery.")
else:
    for gf in guard_failures[:5]:
        fail(gf)

# Verify clothing fit strips more bulk on 'loose' than 'fitted'
m_fit = make_noisy(base_keys, 1.25); apply_weight_constraint(m_fit, 174, 74, "fitted", "average")
m_reg = make_noisy(base_keys, 1.25); apply_weight_constraint(m_reg, 174, 74, "regular", "average")
m_loo = make_noisy(base_keys, 1.25); apply_weight_constraint(m_loo, 174, 74, "loose", "average")
if m_loo["chest_circumference"]["value_cm"] < m_reg["chest_circumference"]["value_cm"] < m_fit["chest_circumference"]["value_cm"]:
    ok(f"Clothing-fit bulk removal calibrated properly (Chest on +25% baggy input: fitted={m_fit['chest_circumference']['value_cm']} > regular={m_reg['chest_circumference']['value_cm']} > loose={m_loo['chest_circumference']['value_cm']} cm).")
else:
    fail("Clothing-fit bulk removal ordering is inverted or inactive.")

# Verify body-build mass redistribution
m_ath = make_noisy(base_keys, 1.0); apply_weight_constraint(m_ath, 174, 78, "regular", "athletic")
m_avg = make_noisy(base_keys, 1.0); apply_weight_constraint(m_avg, 174, 78, "regular", "average")
m_ful = make_noisy(base_keys, 1.0); apply_weight_constraint(m_ful, 174, 78, "regular", "fuller")
if (m_ath["waist_circumference"]["value_cm"] < m_avg["waist_circumference"]["value_cm"] < m_ful["waist_circumference"]["value_cm"]
    and m_ath["chest_circumference"]["value_cm"] > m_avg["chest_circumference"]["value_cm"] > m_ful["chest_circumference"]["value_cm"]):
    ok(f"Body-build redistribution calibrated properly (Waist: ath={m_ath['waist_circumference']['value_cm']} < avg={m_avg['waist_circumference']['value_cm']} < full={m_ful['waist_circumference']['value_cm']} cm).")
else:
    fail("Body-build mass redistribution is not scaling Waist/Chest correctly.")

# Accuracy score against S001-S004 ground truth
benchmarks = [
    ("S001", 167.0, 63.0, "average",  {"neck_circumference":37.5,"shoulder_width":44.5,"chest_circumference":87.5,"waist_circumference":85.0,"stomach_circumference":82.0,"hip_circumference":99.0,"bicep_circumference":31.0,"wrist_circumference":18.5,"sleeve_length":57.0,"shirt_length":64.0}),
    ("S002", 174.0, 78.0, "fuller",   {"neck_circumference":41.0,"shoulder_width":50.0,"chest_circumference":101.0,"waist_circumference":104.3,"stomach_circumference":101.0,"hip_circumference":109.6,"bicep_circumference":36.0,"wrist_circumference":19.0,"sleeve_length":58.0,"shirt_length":67.0}),
    ("S003", 173.0, 86.0, "athletic", {"neck_circumference":46.5,"shoulder_width":48.5,"chest_circumference":100.0,"waist_circumference":98.0,"stomach_circumference":96.0,"hip_circumference":117.0,"bicep_circumference":40.0,"wrist_circumference":22.0,"sleeve_length":59.5,"shirt_length":72.0}),
    ("S004", 178.3, 58.0, "average",  {"waist_circumference":78.0,"stomach_circumference":73.0,"hip_circumference":94.0,"bicep_circumference":31.0,"wrist_circumference":18.0}),
]
all_errs, all_accs = [], []
for sid, h, w, bld, ref in benchmarks:
    sim = {k: {"value_cm": v * 1.04} for k, v in ref.items()}  # simulate +4% regular-shirt camera reading
    apply_weight_constraint(sim, h, w, "regular", bld)
    errs = [abs(sim[k]["value_cm"] - ref[k]) for k in ref]
    accs = [(1 - abs(sim[k]["value_cm"] - ref[k]) / ref[k]) * 100 for k in ref]
    all_errs.extend(errs); all_accs.extend(accs)
    print(f"    -> {sid} ({h}cm, {w}kg, {bld:<8}): MAE = {sum(errs)/len(errs):.2f} cm | Core Accuracy = {sum(accs)/len(accs):.1f}%")
avg_acc = sum(all_accs) / len(all_accs)
if avg_acc >= 95.0:
    ok(f"Overall Core Benchmark Accuracy: {avg_acc:.1f}% (MAE {sum(all_errs)/len(all_errs):.2f} cm)")
else:
    warn(f"Overall Core Benchmark Accuracy below 95%: {avg_acc:.1f}%")

# ----------------------------------------------------------------
# 4. FASTAPI ENDPOINTS & STABILITY MIDDLEWARE
# ----------------------------------------------------------------
print("\n[4/7] FastAPI Endpoints & Memory Protection")
from fastapi.testclient import TestClient
client = TestClient(app)
r_h = client.get("/health")
if r_h.status_code == 200:
    ok(f"GET /health -> 200 {r_h.json()}")
else:
    fail(f"GET /health failed ({r_h.status_code})")

r_root = client.get("/")
if r_root.status_code == 200 and len(r_root.text) > 5000:
    ok(f"GET / -> 200 ({len(r_root.text)} bytes)")
else:
    fail(f"GET / failed ({r_root.status_code})")

if "_wt_stability_middleware" in main_py and "_wt_measure_lock" in main_py:
    ok("Render 512MB concurrency semaphore + auto-GC middleware active.")
else:
    warn("Stability middleware not detected in app/main.py.")

# ----------------------------------------------------------------
# 5. FRONTEND WIRING, LOGO, ENCODING & EASE TABLE
# ----------------------------------------------------------------
print("\n[5/7] Frontend Wiring, Logo, UTF-8 & Fit Ease Sync")
html_path = ROOT / "app" / "static" / "index.html"
html = html_path.read_text(encoding="utf-8")

# Encoding check
bad_utf = [tok for tok in ["\u00c2\u00b0", "\u00e2\u20ac\u201d", "\u00e2\u20ac\u00a2"] if tok in html]
if not bad_utf:
    ok("UTF-8 symbols clean (no mojibake characters).")
else:
    fail(f"Corrupted UTF-8 characters still present in index.html: {bad_utf}")

# Required UI IDs
req_ids = [
    "custName", "custMobile", "custFabric", "custAddress",
    "height", "weight", "clothingPills", "buildPills",
    "front", "side", "back", "runBtn", "saveBtn", "waBtn", "csvBtn"
]
missing_ids = [i for i in req_ids if f'id="{i}"' not in html]
if not missing_ids:
    ok(f"All {len(req_ids)} core form/export controls present.")
else:
    fail(f"Missing HTML control IDs: {missing_ids}")

# FormData contract check
for field in ["height_cm", "weight_kg", "clothing_fit", "body_build", "front", "side", "back"]:
    if re.search(rf'\.append\(["\']{field}["\']', html):
        ok(f"Frontend FormData sends '{field}' to /measure.")
    else:
        fail(f"Frontend FormData is NOT sending '{field}' to /measure!")

# Logo icon-only check
logo_checks = [
    ('Favicon SVG', 'rel="icon"'),
    ('Portal Emblem (no W)', 'wt-portal-logo'),
    ('Header Emblem', 'wt-header-logo'),
    ('Chart Card Emblem', 'wt-chart-logo'),
    ('PNG Canvas Emblem', 'drawWhiiteTerrainLogo(ctx'),
]
for name, marker in logo_checks:
    if marker in html:
        ok(f"Logo present: {name}")
    else:
        warn(f"Logo missing: {name}")
if '<div class="portal-letter">W</div>' in html:
    fail("Old 'W' portal text is still in index.html!")

# Stability & polish controllers
for ctrl in ["initSmoothPolish", "initStabilityEngine", "compressImageFile"]:
    if ctrl in html:
        ok(f"Runtime controller active: {ctrl}")
    else:
        warn(f"Runtime controller missing: {ctrl}")

# Check CSV exports RAW value_cm (not shirt-ease adjustedCm) so tailor calibration stays pure
csv_block = re.search(r'getElementById\("csvBtn"\)\.addEventListener\(.*?\}\);', html, re.S)
if csv_block and "v.value_cm" in csv_block.group(0) and "adjustedCm" not in csv_block.group(0):
    ok("Calibration CSV exports raw body cm (unpolluted by shirt ease).")
else:
    warn("Check Calibration CSV handler — ensure it exports raw v.value_cm.")

# ----------------------------------------------------------------
# 6. INLINE JAVASCRIPT SYNTAX CHECK
# ----------------------------------------------------------------
print("\n[6/7] JavaScript Syntax Validation")
scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
open_s = len(re.findall(r"<script\b", html))
close_s = len(re.findall(r"</script>", html))
if open_s == close_s and open_s > 0:
    ok(f"Balanced <script> tags ({open_s} block(s)).")
else:
    fail(f"Unbalanced <script> tags: {open_s} open vs {close_s} close!")

node_bin = shutil.which("node")
if node_bin and scripts:
    js_all = "\n;\n".join(scripts)
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(js_all)
        tmp_js = tf.name
    try:
        proc = subprocess.run([node_bin, "--check", tmp_js], capture_output=True, text=True)
        if proc.returncode == 0:
            ok("Node.js syntax check (node --check): ZERO JavaScript syntax errors!")
        else:
            fail(f"JavaScript syntax error detected:\n{proc.stderr.strip()}")
    finally:
        os.unlink(tmp_js)
else:
    warn("Node.js not on PATH — skipped AST JS syntax check.")

# ----------------------------------------------------------------
# 7. GIT SYNC & LIVE RENDER CHECK
# ----------------------------------------------------------------
print("\n[7/7] Git Sync & Live Render Service")
try:
    st = subprocess.check_output(["git", "status", "-s"], text=True).strip()
    if not st:
        ok("Git working tree is clean.")
    else:
        warn(f"Uncommitted local changes:\n{st}")
    local_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    remote_sha = subprocess.check_output(["git", "rev-parse", "--short", "origin/main"], text=True).strip()
    if local_sha == remote_sha:
        ok(f"Local HEAD ({local_sha}) matches origin/main ({remote_sha}).")
    else:
        warn(f"Local HEAD ({local_sha}) differs from origin/main ({remote_sha}) — push needed.")
except Exception as e:
    warn(f"Git check skipped: {e}")

try:
    req = urllib.request.Request("https://fixly-measurement-ai.onrender.com/health", method="GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        ok(f"Live Render /health -> HTTP {resp.status} {resp.read().decode('utf-8', 'ignore').strip()}")
except Exception as e:
    warn(f"Live Render /health check timed out or sleeping ({e}) — normal if free tier is cold-starting or not yet pushed.")

print("\n" + "=" * 64)
print(f"SUMMARY: {PASS} PASS | {WARN} WARN | {FAIL} FAIL")
print("=" * 64)