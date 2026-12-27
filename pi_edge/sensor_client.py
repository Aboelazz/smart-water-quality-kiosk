#!/usr/bin/env python3
"""Sensor push client for Raspberry Pi 5.

Reads the ADS1115 (TDS=A0, pH=A1, Turbidity=A2), converts with the same
calibration as pi_edge/server.py, shows readings on the LCD, and POSTs to
the dashboard ingest endpoint every ~3 seconds. The Pi only makes outbound
HTTPS connections, so it works behind NAT with a dynamic IP.

Wiring: ADS1115 VDD->Pin1 (3.3V), SDA->Pin3, SCL->Pin5, GND->Pin9.
TDS is direct to A0. pH and turbidity go through 10k/10k dividers (x2 in code).

Settings come from the environment or a .env file next to this script
(environment wins):
    SENSOR_INGEST_KEY   required, must match the server
    API_URL             default https://smart-water-quality-kiosk.vercel.app/api/sensors/ingest
    PUSH_INTERVAL_SEC   default 3
    WATER_KIOSK_SIMULATE=1  test with reference mineral-water voltages instead of the ADC
"""

from __future__ import annotations

import json
import logging
import os
import platform
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from ml_predict import predict_potability
except Exception:  # noqa: BLE001 - fall back to rules only if module missing
    predict_potability = None  # type: ignore[assignment]

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
CALIBRATION_PATH = BASE_DIR / "calibration.json"
ENV_PATH = BASE_DIR / ".env"

DEFAULT_API_URL = "https://smart-water-quality-kiosk.vercel.app/api/sensors/ingest"
DEFAULT_PUSH_INTERVAL_S = 3.0
SAMPLE_COUNT = 15
SAMPLE_INTERVAL_S = 0.02
HTTP_TIMEOUT_S = 5
CALIBRATION_VERSION = 2

# Simulated mode (WATER_KIOSK_SIMULATE=1) feeds reference mineral-water
# voltages, the same water used for calibration (TDS 127 ppm, pH 7.3, clear).
REFERENCE_TDS_PPM = 127.0
REFERENCE_PH = 7.3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("aqua-edge-sensor")

DEFAULT_CONFIG: dict[str, Any] = {
    "i2c_bus": 1,
    "ads1115_address": "0x48",
    "lcd_address": "0x27",
    "lcd_fallback_address": "0x3F",
    "default_temp_c": 25.0,
}

# Calibrated against bottled mineral water (TDS 127 ppm, pH ~7.3, clear).
# calibration_version=2 tells the server these values are already calibrated
# so it skips the legacy sensor_calibration.js conversion.
DEFAULT_CALIBRATION: dict[str, Any] = {
    "calibrated": True,
    "calibration_version": CALIBRATION_VERSION,
    "a0_tds_multiplier": 1.0,    # TDS direct (no divider)
    "a1_ph_multiplier": 2.0,     # pH through 10k/10k divider
    "a2_turbidity_multiplier": 2.0,  # Turbidity through 10k/10k divider
    "tds_k_value": 3.2152,
    "ph_neutral_voltage": 1.978,
    "ph_slope": -5.7,
    "turbidity_clear_voltage": 1.624,
    "turbidity_slope": -1120.4,  # kept for parity; conversion uses 4.2 factor below
}

_stop_requested = False


def _request_stop(_signum: int, _frame: Any) -> None:
    global _stop_requested
    _stop_requested = True


def load_json(path: Path, defaults: dict[str, Any]) -> dict[str, Any]:
    """Load JSON config, falling back to defaults (same behavior as server.py)."""
    merged = dict(defaults)
    try:
        if path.exists():
            merged.update(json.loads(path.read_text(encoding="utf-8")))
    except Exception as exc:  # noqa: BLE001 - keep the sensor loop alive
        logger.warning("Failed to load %s (%s); using defaults.", path.name, exc)
    return merged


def load_env_file() -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        if not ENV_PATH.exists():
            return values
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            values[key.strip()] = val.strip().strip('"').strip("'")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to read .env (%s); continuing with process env only.", exc)
    return values


def current_env() -> dict[str, str]:
    """File values overlaid by the real process environment (env wins)."""
    merged = load_env_file()
    merged.update(os.environ)
    return merged


def init_ads_channels(config: dict[str, Any]) -> dict[str, Any]:
    """Open ADS1115 over I2C (busio/Blinka on Pi 5). Raises on failure."""
    import board
    import busio
    import adafruit_ads1x15.ads1115 as ADS
    from adafruit_ads1x15.analog_in import AnalogIn

    i2c = busio.I2C(board.SCL, board.SDA)
    ads_addr = int(str(config["ads1115_address"]), 16)
    ads = ADS.ADS1115(i2c, address=ads_addr)

    def pin(index: int) -> int:
        # Older library versions expose ADS.P0..P3; current ones take raw pin numbers.
        return getattr(ADS, f"P{index}", index)

    return {
        "tds": AnalogIn(ads, pin(0)),
        "ph": AnalogIn(ads, pin(1)),
        "turbidity": AnalogIn(ads, pin(2)),
    }


def _tds_curve(v: float) -> float:
    return 133.42 * (v ** 3) - 255.86 * (v ** 2) + 857.39 * v


def _tds_voltage_for_ppm(ppm: float, k_value: float) -> float:
    """Newtons method: find the TDS voltage whose cubic curve yields `ppm`."""
    target = max(0.0, ppm) * 2.0 / max(k_value, 1e-6)
    v = 0.1
    for _ in range(24):
        f = _tds_curve(v) - target
        d = 400.26 * (v ** 2) - 511.72 * v + 857.39
        step = f / d
        v = min(3.0, max(0.0, v - step))
        if abs(step) < 1e-9:
            break
    return v


def simulated_reference_voltages(calibrate: dict[str, Any], temp_c: float = 25.0) -> tuple[float, float, float]:
    """Conditioned voltages that convert to the bottled mineral-water reference.

    Returned for simulated mode so tests/demos exercise the real conversion,
    Edge AI and Decree pipeline with TDS ~127 ppm, pH ~7.3, turbidity 0.2 NTU.
    """
    comp_coeff = 1.0 + 0.02 * (temp_c - 25.0)
    v_tds = _tds_voltage_for_ppm(REFERENCE_TDS_PPM, float(calibrate["tds_k_value"])) * comp_coeff
    v_ph = float(calibrate["ph_neutral_voltage"]) + (REFERENCE_PH - 7.0) * (3.5 / float(calibrate["ph_slope"]))
    v_turb = float(calibrate["turbidity_clear_voltage"]) + 0.004
    return v_tds, v_ph, v_turb


def read_median_voltages(
    channels: dict[str, Any] | None,
    calibrate: dict[str, Any],
    temp_c: float = 25.0,
) -> tuple[float, float, float]:
    """Median of 15 samples per channel, then divider multipliers (mirrors server.py)."""
    if channels is None:
        return simulated_reference_voltages(calibrate, temp_c)
    v0: list[float] = []
    v1: list[float] = []
    v2: list[float] = []
    for _ in range(SAMPLE_COUNT):
        v0.append(float(channels["tds"].voltage))
        v1.append(float(channels["ph"].voltage))
        v2.append(float(channels["turbidity"].voltage))
        time.sleep(SAMPLE_INTERVAL_S)
    return (
        statistics.median(v0) * float(calibrate["a0_tds_multiplier"]),
        statistics.median(v1) * float(calibrate["a1_ph_multiplier"]),
        statistics.median(v2) * float(calibrate["a2_turbidity_multiplier"]),
    )


def convert_readings(v_tds: float, v_ph: float, v_turb: float, calibrate: dict[str, Any], temp_c: float) -> tuple[float, float, float]:
    """Convert conditioned voltages to engineering units (mirrors server.py exactly)."""
    comp_coeff = 1.0 + 0.02 * (temp_c - 25.0)
    comp_v = max(0.0, v_tds / comp_coeff)
    tds = (
        133.42 * (comp_v ** 3)
        - 255.86 * (comp_v ** 2)
        + 857.39 * comp_v
    ) * float(calibrate["tds_k_value"]) * 0.5
    tds = max(0.0, round(tds, 1))

    ph = 7.0 + (v_ph - float(calibrate["ph_neutral_voltage"])) * (float(calibrate["ph_slope"]) / 3.5)
    ph = max(0.0, min(14.0, round(ph, 2)))

    clear_v = float(calibrate["turbidity_clear_voltage"])
    turbidity = 0.2 if v_turb >= clear_v else max(0.0, (clear_v - v_turb) * 4.2)
    turbidity = round(turbidity, 2)
    return tds, ph, turbidity


def classify_local(tds: float, ph: float, turbidity: float) -> tuple[int, str, str]:
    """Mirror the server-side Decree 458/2007 classification + quality score.

    Returns (score, filter_label, quality_word) where quality_word is one of
    GOOD / NORMAL / BAD for the 16x2 LCD.
    """
    if tds >= 600.0:
        label = "7-Stage RO"
    elif turbidity > 5.0:
        label = "5-Stage"
    elif turbidity > 1.0:
        label = "3-Stage"
    else:
        label = "No Filter"

    score = 100.0
    if tds > 300:
        score -= min(42.0, (tds - 300.0) * 0.045)
    elif tds < 50:
        score -= 8.0
    if ph < 6.5:
        score -= min(22.0, (6.5 - ph) * 18.0)
    elif ph > 8.5:
        score -= min(22.0, (ph - 8.5) * 18.0)
    if turbidity > 1.0:
        score -= min(36.0, (turbidity - 1.0) * 4.5)
    score_int = max(5, min(100, int(round(score))))

    if score_int >= 85:
        word = "GOOD"
    elif score_int >= 60:
        word = "NORMAL"
    else:
        word = "BAD"
    return score_int, label, word


def init_lcd(config: dict[str, Any]):
    """Initialize the 16x2 I2C LCD (PCF8574), trying primary then fallback address."""
    from RPLCD.i2c import CharLCD

    last_exc: Exception | None = None
    for addr_key in ("lcd_address", "lcd_fallback_address"):
        try:
            addr = int(str(config[addr_key]), 16)
            lcd = CharLCD("PCF8574", addr, port=int(config["i2c_bus"]), cols=16, rows=2)
            lcd.clear()
            return lcd, addr
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise last_exc or RuntimeError("LCD initialization failed")


def update_lcd(lcd: Any, tds: float, ph: float, turbidity: float, score: int, word: str) -> bool:
    """Render readings (line 1) and water quality verdict (line 2)."""
    try:
        line1 = f"TDS:{tds:.0f} pH:{ph:.1f}"[:16].ljust(16)
        line2 = f"NTU:{turbidity:.1f} {word} {score}"[:16].ljust(16)
        lcd.cursor_pos = (0, 0)
        lcd.write_string(line1)
        lcd.cursor_pos = (1, 0)
        lcd.write_string(line2)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("LCD update failed: %s", exc)
        return False


def init_relays() -> dict[int, Any]:
    """Relay outputs: IN1=GPIO17 (fill pump), IN2=GPIO27 (drain pump).

    Standard SRD relay boards are active-LOW, so active_high=False makes
    device.on() energize the relay and device.off() release it.
    """
    from gpiozero import OutputDevice

    devices = {
        1: OutputDevice(17, active_high=False, initial_value=False),
        2: OutputDevice(27, active_high=False, initial_value=False),
    }
    for dev in devices.values():
        dev.off()
    return devices


def post_command_status(base: str, api_key: str, command_id: str, status: str,
                        attempts: int = 3) -> bool:
    """POST a command status update, retrying transient failures.

    Completion updates use the default retries; "running" is sent once so a
    network outage cannot delay the local 15-second relay shutoff deadline.
    """
    delay = 0.5
    for attempt in range(1, max(1, attempts) + 1):
        try:
            code, body = post_reading(f"{base}/commands/{command_id}/status", api_key, {"status": status})
        except Exception as exc:  # noqa: BLE001
            if attempt >= attempts:
                logger.warning("Command status post failed (%s) after %d attempt(s): %s", status, attempt, exc)
                return False
            logger.warning(
                "Command status post failed (%s, attempt %d/%d): %s; retrying in %.1fs",
                status, attempt, attempts, exc, delay,
            )
            time.sleep(delay)
            delay *= 2
            continue
        if 200 <= code < 300:
            return True
        if 400 <= code < 500:
            logger.warning("Command status %s for %s -> HTTP %d: %s", status, command_id[:8], code, body[:200])
            return False
        if attempt >= attempts:
            logger.warning(
                "Command status %s for %s -> HTTP %d after %d attempt(s): %s",
                status, command_id[:8], code, attempt, body[:200],
            )
            return False
        logger.warning(
            "Command status %s for %s -> HTTP %d (attempt %d/%d); retrying in %.1fs",
            status, command_id[:8], code, attempt, attempts, delay,
        )
        time.sleep(delay)
        delay *= 2
    return False


def poll_and_drive_pumps(base: str, api_key: str, relays: dict[int, Any] | None,
                         deadlines: dict[int, float], active: dict[int, str], simulate: bool) -> None:
    """Expire finished runs, then start the oldest pending pump command."""
    now = time.monotonic()
    for pump in list(active.keys()):
        if now >= deadlines.get(pump, 0.0):
            cmd_id = active.pop(pump)
            if relays and pump in relays:
                try:
                    relays[pump].off()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Pump %s relay off failed: %s", pump, exc)
            logger.info("Pump %s finished its run, relay off", pump)
            post_command_status(base, api_key, cmd_id, "done")
            deadlines[pump] = 0.0

    req = urllib.request.Request(f"{base}/commands?status=pending", method="GET")
    req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with _open(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Command poll failed: %s", exc)
        return

    for cmd in data.get("commands", []):
        pump = int(cmd.get("pump", 0))
        cmd_id = str(cmd.get("id", ""))
        if pump not in (1, 2) or not cmd_id:
            continue
        if any(deadlines.get(p, 0.0) > now for p in (1, 2)):
            continue  # another pump is running; leave pending for a later cycle
        duration = float(cmd.get("durationSec") or 15)
        if relays and pump in relays:
            try:
                relays[pump].on()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Pump %s relay on failed: %s", pump, exc)
                post_command_status(base, api_key, cmd_id, "failed")
                continue
        logger.info("Pump %s started for %.0fs (command %s%s)", pump, duration, cmd_id[:8], " [simulated]" if simulate else "")
        deadlines[pump] = now + duration
        active[pump] = cmd_id
        post_command_status(base, api_key, cmd_id, "running", attempts=1)
        break


_opener_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_preferred_via_proxy = False


def _open(req: urllib.request.Request, timeout: float = HTTP_TIMEOUT_S):
    """Open a request preferring the last path that worked.

    Direct connection first (works on any normal router/Wi-Fi network);
    if that fails at the network level, fall back to the environment
    proxy (the laptop-cable setup). HTTPError responses are re-raised
    immediately since the server was reachable.
    """
    global _preferred_via_proxy
    order = ["proxy", "direct"] if _preferred_via_proxy else ["direct", "proxy"]
    last_exc: Exception | None = None
    for mode in order:
        try:
            opener = _opener_direct if mode == "direct" else urllib.request.build_opener()
            resp = opener.open(req, timeout=timeout)
            _preferred_via_proxy = mode == "proxy"
            return resp
        except urllib.error.HTTPError:
            _preferred_via_proxy = mode == "proxy"
            raise
        except Exception as exc:  # noqa: BLE001 - connectivity issues only
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def post_reading(url: str, api_key: str, payload: dict[str, Any]) -> tuple[int, str]:
    """POST one reading. Returns (status, body). Raises on network errors."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", f"Bearer {api_key}")
    req.add_header("X-API-Key", api_key)
    try:
        with _open(req, timeout=HTTP_TIMEOUT_S) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")[:300]


def push_with_retries(url: str, api_key: str, payload: dict[str, Any]) -> bool:
    """Retry transient failures with backoff; 4xx config/auth errors are not retried."""
    delay = 1.0
    for attempt in range(1, 4):
        try:
            status, body = post_reading(url, api_key, payload)
        except Exception as exc:  # noqa: BLE001 - network down etc.
            logger.warning("Push attempt %d failed (%s); retrying in %.0fs", attempt, exc, delay)
            time.sleep(delay)
            delay *= 2
            continue
        if 200 <= status < 300:
            logger.info("Pushed TDS=%.1f pH=%.2f NTU=%.2f -> %s", payload["tds"], payload["ph"], payload["turbidity"], body.strip())
            return True
        if 400 <= status < 500:
            logger.error("Push rejected HTTP %d: %s (check SENSOR_INGEST_KEY)", status, body)
            return False
        logger.warning("Push attempt %d got HTTP %d: %s; retrying in %.0fs", attempt, status, body, delay)
        time.sleep(delay)
        delay *= 2
    return False


def main() -> None:
    import signal

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    config = load_json(CONFIG_PATH, DEFAULT_CONFIG)
    calibrate = load_json(CALIBRATION_PATH, DEFAULT_CALIBRATION)
    channels: dict[str, Any] | None = None
    failures = 0
    lcd = None
    lcd_warned = False
    relays: dict[int, Any] | None = None
    relays_warned = False
    pump_deadlines: dict[int, float] = {1: 0.0, 2: 0.0}
    active_pumps: dict[int, str] = {}

    logger.info("AQUA-EDGE sensor push client starting (no servo logic).")
    while not _stop_requested:
        cycle_start = time.monotonic()
        try:
            cfg = current_env()
            api_key = cfg.get("SENSOR_INGEST_KEY", "").strip()
            url = cfg.get("API_URL") or cfg.get("SENSOR_API_URL") or DEFAULT_API_URL
            try:
                interval = float(cfg.get("PUSH_INTERVAL_SEC") or DEFAULT_PUSH_INTERVAL_S)
            except ValueError:
                interval = DEFAULT_PUSH_INTERVAL_S
            if interval <= 0:
                interval = DEFAULT_PUSH_INTERVAL_S

            if not api_key:
                failures += 1
                backoff = min(60.0, float(2 ** min(failures, 6)))
                logger.error("SENSOR_INGEST_KEY is not set (env or .env next to script); retrying in %.0fs", backoff)
                _sleep_or_stop(backoff)
                continue

            simulate = cfg.get("WATER_KIOSK_SIMULATE", "").strip().lower() in {"1", "true", "yes"}
            if channels is None and not simulate:
                try:
                    channels = init_ads_channels(config)
                    logger.info("ADS1115 initialized at %s", config["ads1115_address"])
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    backoff = min(60.0, float(2 ** min(failures, 6)))
                    logger.warning("ADS1115 unavailable (%s); retrying in %.0fs", exc, backoff)
                    _sleep_or_stop(backoff)
                    continue

            temp_c = float(config.get("default_temp_c", 25.0))
            v_tds, v_ph, v_turb = read_median_voltages(channels if not simulate else None, calibrate, temp_c)
            tds, ph, turbidity = convert_readings(v_tds, v_ph, v_turb, calibrate, temp_c)

            if not simulate:
                if lcd is None:
                    try:
                        lcd, lcd_addr = init_lcd(config)
                        logger.info("LCD initialized at 0x%02X", lcd_addr)
                        lcd_warned = False
                    except Exception as exc:  # noqa: BLE001
                        if not lcd_warned:
                            logger.warning("LCD unavailable (%s); continuing without display", exc)
                            lcd_warned = True
                if lcd is not None:
                    lcd_score, _lcd_label, lcd_word = classify_local(tds, ph, turbidity)
                    if not update_lcd(lcd, tds, ph, turbidity, lcd_score, lcd_word):
                        lcd = None

            ml = None
            if predict_potability is not None:
                try:
                    # convert_readings already corrects TDS to 25 degC; pH still
                    # needs the ML module's temperature correction.
                    ml = predict_potability(ph, tds, turbidity, temp_c, tds_already_compensated=True)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("ML inference failed (%s); sending without ML fields", exc)
                    ml = None

            payload = {
                "tds": tds,
                "ph": ph,
                "turbidity": turbidity,
                "temperature_c": temp_c,
                "calibration_version": CALIBRATION_VERSION if calibrate.get("calibrated", True) else 0,
                "deviceId": platform.node() or "unknown",
                "client_ts": datetime.now(timezone.utc).isoformat(),
            }
            if ml is not None:
                payload["ml"] = ml
                logger.info(
                    "Edge AI: %s (P=%.3f, confidence=%d%%, band=%s, source=%s)",
                    "potable" if ml.get("ml_potability") == 1 else "not potable",
                    float(ml.get("ml_prob_potable") or 0.0),
                    int(ml.get("ml_confidence") or 0),
                    ml.get("band"),
                    ml.get("ml_source"),
                )

            if not simulate and relays is None:
                try:
                    relays = init_relays()
                    logger.info("Pump relays initialized (IN1=GPIO17 fill, IN2=GPIO27 drain)")
                    relays_warned = False
                except Exception as exc:  # noqa: BLE001
                    if not relays_warned:
                        logger.warning("Pump relays unavailable (%s); pump commands will be skipped", exc)
                        relays_warned = True
            api_base = url.rsplit("/ingest", 1)[0] if "/ingest" in url else url.rstrip("/")
            poll_and_drive_pumps(api_base, api_key, relays, pump_deadlines, active_pumps, simulate)

            if push_with_retries(url, api_key, payload):
                failures = 0
            else:
                failures += 1

            elapsed = time.monotonic() - cycle_start
            _sleep_or_stop(max(0.5, interval - elapsed))
        except Exception as exc:  # noqa: BLE001 - the loop must never crash
            failures += 1
            backoff = min(60.0, float(2 ** min(failures, 6)))
            logger.warning("Cycle failed (%s); retrying in %.0fs", exc, backoff)
            _sleep_or_stop(backoff)

    if relays:
        for dev in relays.values():
            try:
                dev.off()
            except Exception:
                pass
    logger.info("Sensor push client stopped.")


def _sleep_or_stop(seconds: float) -> None:
    end = time.monotonic() + max(0.0, seconds)
    while not _stop_requested and time.monotonic() < end:
        time.sleep(min(0.5, end - time.monotonic()))


if __name__ == "__main__":
    main()
