#!/usr/bin/env bash
# One-command Pi fix: verify/deploy the Edge AI client, read raw ADS1115
# voltages, recalibrate calibration.json (v2) against bottled mineral water
# (TDS 127 ppm, pH ~7.3, clear), restart aqua-edge-sensor.service and
# verify the live push + cloud payload.
#
# Run ON THE RASPBERRY PI from ~/water_kiosk with the probes submerged in the
# reference bottled mineral water:
#
#   bash fix_pi.sh
#
# It never calibrates a flatlined or rail-saturated channel: if the pH probe
# is electrically stuck/dried out, the script stops, warns clearly and asks
# for a wiring/probe fix first. A backup of calibration.json is kept.

set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$APP_DIR"

PY="$APP_DIR/venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || command -v python || true)"
fi
if [ -z "$PY" ]; then
  echo "ERROR: python3 not found" >&2
  exit 1
fi

echo "=== [A] Deploy / dependency / model check (deploy_ml.sh, restart handled below) ==="
SKIP_RESTART=1 bash "$APP_DIR/deploy_ml.sh"

echo
echo "=== [B] Live raw ADS1115 diagnostics + recalibration + restart + verification ==="
"$PY" "$APP_DIR/diagnose_calibrate.py" --apply "$@"
