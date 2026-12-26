#!/usr/bin/env bash
# One-time calibration fix for the Pi (run from ~/water_kiosk on the Pi).
#
# The Pi's built-in defaults were wrong for this probe set:
#   TDS read ~7x too low, pH read too high, turbidity read cloudy in clear water.
# Measured against bottled mineral water (TDS 127 ppm, pH ~7.3, clear):
#   TDS_FACTOR          10.0  -> 3.2151598734177213 was too weak; measured need is ~x3.2
#                               on the reported value (see sensor_calibration.js on server)
#   ph_neutral_voltage  2.5   -> 1.978  (conditioned V that means pH 7)
#   turbidity_clear     4.1   -> 1.624  (conditioned V in clear water)
#
# This script only rewrites calibration.json with the corrected constants
# and restarts the sensor service. No code changes needed on the Pi:
# server-side calibration already corrects values in the meantime, so run
# this only when you next have terminal access to the Pi.

set -euo pipefail
cd "$(dirname "$0")"

cat > calibration.json <<'JSON'
{
  "calibrated": true,
  "notes": "Adjusted against bottled mineral water (TDS 127 ppm, pH ~7.3, clear). Server also applies sensor_calibration.js until this restarts.",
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
echo "Done. Watch the dashboard: TDS ~127, pH ~7.2-7.4, turbidity ~0."
