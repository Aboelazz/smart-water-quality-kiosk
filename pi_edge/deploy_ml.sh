#!/usr/bin/env bash
# Deploy the offline Edge AI model on the Raspberry Pi 5.
#
# Run on the Pi from the deployed water_kiosk folder (~/water_kiosk) after
# copying the updated pi_edge files there:
#   sensor_client.py, ml_predict.py, calibration.json, deploy_ml.sh,
#   diagnose_calibrate.py, fix_pi.sh, models/
#
# The script checks the files, upgrades calibration.json to calibration v2,
# installs numpy/joblib/scikit-learn in the venv if needed, runs offline
# inference smoke tests (joblib + NumPy paths) and restarts the service.
# If joblib/scikit-learn cannot be installed, ml_predict.py still works via
# the exported NumPy weights (models/logistic_weights.npz).
#
# For the full live fix (deploy + raw ADS1115 diagnostics + recalibration
# against bottled mineral water + restart + journal/cloud verification), run
#   bash fix_pi.sh
# Set SKIP_RESTART=1 to let a caller (fix_pi.sh) handle the restart itself.

set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$APP_DIR"

SERVICE_NAME="${SERVICE_NAME:-aqua-edge-sensor.service}"
PY="$APP_DIR/venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || command -v python || true)"
fi
if [ -z "$PY" ]; then
  echo "ERROR: python3 not found" >&2
  exit 1
fi

echo "[1/5] Checking deployed files in $APP_DIR"
missing=0
for f in sensor_client.py ml_predict.py calibration.json models/logistic_regression.joblib models/logistic_weights.npz models/model_metadata.json; do
  if [ ! -f "$f" ]; then
    echo "  MISSING: $f"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo "Copy the pi_edge files (including models/) into $APP_DIR, then rerun." >&2
  exit 1
fi
echo "  files OK"

echo "[2/5] Calibration metadata"
if [ -f calibration.json ] && [ ! -f calibration.json.bak ]; then
  cp calibration.json calibration.json.bak
fi
"$PY" - <<'PY'
import json
from pathlib import Path

path = Path("calibration.json")
cal = json.loads(path.read_text(encoding="utf-8"))
changed = False
if not cal.get("calibrated"):
    cal.update({
        "calibrated": True,
        "tds_k_value": 3.2152,
        "ph_neutral_voltage": 1.978,
        "ph_slope": -5.7,
        "turbidity_clear_voltage": 1.624,
        "turbidity_slope": -1120.4,
    })
    changed = True
if cal.get("calibration_version") != 2:
    cal["calibration_version"] = 2
    changed = True
if changed:
    path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
print("  calibration.json: calibrated=%s version=%s tds_k=%s pH_neutral=%s turb_clear=%s" % (
    cal.get("calibrated"), cal.get("calibration_version"), cal.get("tds_k_value"),
    cal.get("ph_neutral_voltage"), cal.get("turbidity_clear_voltage")))
PY

echo "[3/5] Python dependencies (numpy, joblib, scikit-learn)"
if "$PY" -c "import numpy, joblib, sklearn" >/dev/null 2>&1; then
  echo "  already installed"
else
  if [ -x "$APP_DIR/venv/bin/pip" ]; then
    "$APP_DIR/venv/bin/pip" install --quiet --disable-pip-version-check --upgrade numpy joblib scikit-learn || \
      echo "  WARNING: pip install failed; NumPy weights fallback is used if numpy is present"
  else
    echo "  WARNING: venv/bin/pip not found; install numpy joblib scikit-learn manually"
  fi
fi
"$PY" - <<'PY'
for mod in ("numpy", "joblib", "sklearn"):
    try:
        m = __import__(mod)
        print(f"  {mod} {getattr(m, '__version__', '?')}")
    except Exception as exc:
        print(f"  {mod} unavailable ({exc})")
PY

echo "[4/5] Syntax + offline inference smoke test"
"$PY" -m py_compile ml_predict.py sensor_client.py
"$PY" - <<'PY'
import json

from ml_predict import predict_potability

cases = {
    "mineral": (7.3, 127.0, 0.5, 25.0),
    "high_tds": (7.0, 1270.0, 0.4, 25.0),
    "high_turbidity": (7.2, 200.0, 8.0, 25.0),
    "low_ph": (5.4, 200.0, 0.5, 25.0),
}
results = {name: predict_potability(*args) for name, args in cases.items()}
for name, result in results.items():
    print(f"  {name}: {json.dumps(result, sort_keys=True)}")
assert results["mineral"]["ml_potability"] == 1
assert results["mineral"]["band"] == "potable"
assert results["mineral"]["safe"] is True
assert results["high_tds"]["ml_potability"] == 0
assert results["high_turbidity"]["band"] == "unsafe"
assert results["low_ph"]["band"] == "unsafe"
print("  model OK")
PY
AQUA_ML_FORCE_NUMPY=1 "$PY" - <<'PY'
from ml_predict import predict_potability

r = predict_potability(7.3, 127.0, 0.5, 25.0)
print(f"  numpy fallback: source={r['ml_source']} prob={r['ml_prob_potable']} "
      f"confidence={r['ml_confidence']} band={r['band']}")
assert r["ml_potability"] == 1
assert abs(r["ml_prob_potable"] - 0.891) <= 0.002
assert r["ml_source"] == "logistic_weights.npz"
PY

echo "[5/5] Restarting $SERVICE_NAME"
if [ "${SKIP_RESTART:-0}" = "1" ]; then
  echo "  SKIP_RESTART=1 set; restart is handled by the caller."
elif command -v systemctl >/dev/null 2>&1 && systemctl cat "$SERVICE_NAME" >/dev/null 2>&1; then
  sudo systemctl restart "$SERVICE_NAME"
  sleep 8
  systemctl --no-pager --full status "$SERVICE_NAME" | sed -n '1,12p' || true
  echo "  recent logs:"
  journalctl -u "$SERVICE_NAME" -n 15 --no-pager || true
else
  echo "  WARNING: $SERVICE_NAME is not installed; run sensor_client.py manually."
fi
echo "Done. The dashboard shows the Edge AI verdict/confidence once calibration_version=2 payloads arrive."
