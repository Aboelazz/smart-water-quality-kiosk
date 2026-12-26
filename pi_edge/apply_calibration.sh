#!/usr/bin/env bash
# Write the calibrated probe constants on the Pi (run from ~/water_kiosk).
#
# The Pi's built-in defaults were wrong for this probe set:
#   TDS read ~3.2x too low, pH read too high, turbidity read cloudy in clear water.
# Measured against bottled mineral water (TDS 127 ppm, pH ~7.3, clear):
#   tds_k_value            1.0   -> 3.2152
#   ph_neutral_voltage     2.5   -> 1.978
#   turbidity_clear_voltage 4.1  -> 1.624
#
# Requires the updated sensor_client.py (calibration_version=2) so the server
# skips its legacy sensor_calibration.js conversion instead of double-calibrating.

set -euo pipefail
cd "$(dirname "$0")"

if ! grep -q "calibration_version" sensor_client.py 2>/dev/null; then
  echo "ERROR: sensor_client.py does not send calibration_version yet." >&2
  echo "Copy the new sensor_client.py, ml_predict.py and models/ here, then run deploy_ml.sh." >&2
  exit 1
fi

if [ -f calibration.json ]; then
  cp -n calibration.json calibration.json.bak 2>/dev/null || true
fi

cat > calibration.json <<'JSON'
{
  "calibrated": true,
  "calibration_version": 2,
  "notes": "Adjusted against bottled mineral water (TDS 127 ppm, pH ~7.3, clear). Pi computes calibrated readings locally; server skips legacy recalibration when calibration_version >= 2.",
  "a0_tds_multiplier": 1.0,
  "a1_ph_multiplier": 2.0,
  "a2_turbidity_multiplier": 2.0,
  "tds_k_value": 3.2152,
  "ph_neutral_voltage": 1.978,
  "ph_slope": -5.7,
  "turbidity_clear_voltage": 1.624,
  "turbidity_slope": -1120.4
}
JSON

echo "calibration.json updated:"
cat calibration.json
sudo systemctl restart aqua-edge-sensor.service
echo "service restarted, last log lines:"
sleep 6
journalctl -u aqua-edge-sensor.service -n 8 --no-pager || true
echo "Done. Watch the dashboard: TDS ~127, pH ~7.2-7.4, turbidity ~0.2 NTU."
