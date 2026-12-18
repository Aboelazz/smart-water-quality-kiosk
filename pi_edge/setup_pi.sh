#!/usr/bin/env bash
set -euo pipefail

PI_USER="${1:-$USER}"
APP_DIR="/home/${PI_USER}/water_kiosk"

echo "[1/5] Installing Raspberry Pi 4 dependencies and enabling I2C..."
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip i2c-tools python3-rpi.gpio python3-lgpio libopenblas-dev

if command -v raspi-config >/dev/null 2>&1; then
  sudo raspi-config nonint do_i2c 0
fi

echo "[2/5] Scanning I2C bus 1..."
sudo i2cdetect -y 1 || true

echo "[3/5] Setting up Python virtual environment in ${APP_DIR}..."
mkdir -p "${APP_DIR}"
cd "${APP_DIR}"
python3 -m venv --system-site-packages venv
"${APP_DIR}/venv/bin/pip" install --upgrade pip
"${APP_DIR}/venv/bin/pip" install -r "${APP_DIR}/requirements.txt"

echo "[4/5] Installing water-kiosk.service..."
sed "s/PI_USER_PLACEHOLDER/${PI_USER}/g" "${APP_DIR}/water-kiosk.service" | sudo tee /etc/systemd/system/water-kiosk.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable water-kiosk.service
sudo systemctl restart water-kiosk.service

echo "[5/5] Service status:"
sudo systemctl --no-pager status water-kiosk.service
