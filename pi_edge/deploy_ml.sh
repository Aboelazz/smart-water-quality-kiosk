#!/usr/bin/env bash
# Installs the offline ML pipeline on the Pi (run from ~/water_kiosk on the Pi).
# Copies the 2 KB Logistic Regression model next to sensor_client.py,
# installs joblib/scikit-learn if missing, and restarts the service.
# If anything is missing the client falls back to Decree rules only.

set -euo pipefail
cd "$(dirname "$0")"

mkdir -p models
cp ../ml_pipeline/models/logistic_regression.joblib models/ 2>/dev/null || true
cp ../ml_pipeline/models/model_metadata.json models/ 2>/dev/null || true
cp ../pi_edge/models/logistic_weights.npz models/ 2>/dev/null || true
cp ../pi_edge/models/logistic_regression.joblib models/ 2>/dev/null || true
cp ../pi_edge/models/model_metadata.json models/ 2>/dev/null || true

if [ -x venv/bin/pip ]; then
  venv/bin/pip install --quiet joblib scikit-learn 2>&1 | tail -2 || true
  venv/bin/python -c "import joblib, sklearn; print('joblib+sklearn OK')" || echo "joblib/sklearn unavailable, numpy fallback will be used"
else
  echo "venv not found, skipping pip installs"
fi

python3 -m py_compile ml_predict.py sensor_client.py && echo "syntax OK"
sudo systemctl restart aqua-edge-sensor.service
sleep 8
journalctl -u aqua-edge-sensor.service -n 12 --no-pager || true
echo "Done. The dashboard should now show ml fields on each reading."
