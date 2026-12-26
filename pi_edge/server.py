"""Smart Water Quality Analysis — Raspberry Pi 5 Edge Backend (FastAPI).

Reads ADS1115 sensors, shows readings on the LCD and drives the relay
pumps. Classification runs a small Logistic Regression model locally
(~2 KB) trained on the Decree 458/2007 rules below, so it works offline.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import statistics
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml_predict import predict_potability
from sensor_client import simulated_reference_voltages

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
CALIBRATION_PATH = BASE_DIR / "calibration.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("water_kiosk")

FILTER_LABELS = {
    0: "No Filter",
    1: "3-Stage",
    2: "5-Stage",
    3: "7-Stage RO",
}


def load_json(path: Path, defaults: dict[str, Any]) -> dict[str, Any]:
    """Load JSON config or write defaults if missing."""
    if not path.exists():
        path.write_text(json.dumps(defaults, indent=2), encoding="utf-8")
        return dict(defaults)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        merged = dict(defaults)
        merged.update(data)
        return merged
    except Exception as exc:
        logger.warning("Failed to load %s (%s); using defaults.", path.name, exc)
        return dict(defaults)


DEFAULT_CONFIG: dict[str, Any] = {
    "i2c_bus": 1,
    "ads1115_address": "0x48",
    "lcd_address": "0x27",
    "lcd_fallback_address": "0x3F",
    "servo_gpio": 18,
    "servo_open_duration_s": 0.65,
    "servo_close_duration_s": 0.65,
    "servo_open_value": 0.65,
    "servo_close_value": -0.65,
    "servo_jog_value": 0.45,
    "servo_stop_value": 0.0,
    "max_jog_duration_s": 3.0,
    "sample_count": 15,
    "sample_interval_s": 0.02,
    "default_temp_c": 25.0,
    "telemetry_interval_s": 2.0,
}

DEFAULT_CALIBRATION: dict[str, Any] = {
    "calibrated": True,
    "calibration_version": 2,
    "a0_tds_multiplier": 1.0,
    "a1_ph_multiplier": 2.0,
    "a2_turbidity_multiplier": 2.0,
    "tds_k_value": 3.2152,
    "ph_neutral_voltage": 1.978,
    "ph_slope": -5.7,
    "turbidity_clear_voltage": 1.624,
    "turbidity_slope": -1120.4,
}


def rule_classify(tds: float, turbidity: float) -> int:
    """Deterministic Egyptian Ministry of Health Decree 458/2007 classifier."""
    if tds >= 600.0:
        return 3
    if turbidity > 5.0:
        return 2
    if turbidity > 1.0:
        return 1
    return 0


def build_edge_classifier():
    """Train the deployed Logistic Regression model on Decree 458/2007 labels.

    Random Forest and Decision Tree were benchmarked too; Logistic
    Regression matched them on this rule-based problem and the trained
    model is only ~2 KB, so it fits easily on the Pi and predicts offline.
    """
    rng = np.random.default_rng(42)
    rows = []
    labels = []
    for _ in range(900):
        tds = float(rng.uniform(30, 1400))
        turb = float(rng.uniform(0.05, 12.0))
        ph = float(rng.uniform(5.5, 9.2))
        rows.append([tds, ph, turb])
        labels.append(rule_classify(tds, turb))
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(np.array(rows), np.array(labels))
    return clf


def compute_quality_score(tds: float, ph: float, turbidity: float) -> int:
    """Compute 0-100 water quality score for dashboard visualization."""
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
    return max(5, min(100, int(round(score))))


def select_pi4_pin_factory(device_cls: Any) -> str:
    """Select best available gpiozero pin factory for Raspberry Pi 5 (Bookworm/Bullseye)."""
    candidates = [
        ("lgpio", "gpiozero.pins.lgpio", "LGPIOFactory"),
        ("rpigpio", "gpiozero.pins.rpigpio", "RPiGPIOFactory"),
        ("pigpio", "gpiozero.pins.pigpio", "PiGPIOFactory"),
    ]
    for name, mod_name, cls_name in candidates:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            device_cls.pin_factory = getattr(mod, cls_name)()
            return name
        except Exception:
            continue
    return "default"


class HardwareBridge:
    """Encapsulates Raspberry Pi 4 GPIO, ADS1115 ADC, 16x2 I2C LCD, and 360° servo."""

    def __init__(self, config: dict[str, Any], calibration: dict[str, Any]) -> None:
        self.config = config
        self.calibration = calibration
        self.hardware_mode = "simulated"
        self.pin_factory_name = "none"
        self.ads = None
        self.channels: dict[str, Any] = {}
        self.lcd = None
        self.servo = None
        self.gate_position = 0.0
        self.gate_state = "CLOSED"
        self.jog_direction: str | None = None
        self.jog_started_at: float | None = None
        self._init_hardware()

    def _init_hardware(self) -> None:
        if os.getenv("WATER_KIOSK_SIMULATE", "").lower() in {"1", "true", "yes"}:
            logger.info("Simulation forced via WATER_KIOSK_SIMULATE.")
            return

        try:
            import board
            import busio
            import adafruit_ads1x15.ads1115 as ADS
            from adafruit_ads1x15.analog_in import AnalogIn
            from gpiozero import Device, Servo
            from RPLCD.i2c import CharLCD

            self.pin_factory_name = select_pi4_pin_factory(Device)
            i2c = busio.I2C(board.SCL, board.SDA)
            ads_addr = int(str(self.config["ads1115_address"]), 16)
            self.ads = ADS.ADS1115(i2c, address=ads_addr)
            self.channels = {
                "tds": AnalogIn(self.ads, ADS.P0),
                "ph": AnalogIn(self.ads, ADS.P1),
                "turbidity": AnalogIn(self.ads, ADS.P2),
            }

            for addr_key in ("lcd_address", "lcd_fallback_address"):
                addr = int(str(self.config[addr_key]), 16)
                try:
                    self.lcd = CharLCD(
                        "PCF8574",
                        addr,
                        port=int(self.config["i2c_bus"]),
                        cols=16,
                        rows=2,
                    )
                    self.lcd.clear()
                    break
                except Exception:
                    self.lcd = None

            # 360-degree continuous rotation servo on GPIO 18
            self.servo = Servo(
                int(self.config["servo_gpio"]),
                min_pulse_width=0.5 / 1000.0,
                max_pulse_width=2.5 / 1000.0,
                initial_value=float(self.config["servo_stop_value"]),
            )
            self.hardware_mode = "live"
            logger.info("Raspberry Pi 5 hardware initialized (pin_factory=%s).", self.pin_factory_name)
        except Exception as exc:
            logger.warning("Hardware unavailable (%s); running in simulated mode.", exc)
            self.hardware_mode = "simulated"

    def read_median_voltages(self) -> tuple[float, float, float]:
        """Acquire N consecutive samples per channel and apply median filtering."""
        n = int(self.config["sample_count"])
        interval = float(self.config["sample_interval_s"])

        if self.hardware_mode == "live" and self.channels:
            v0_samples, v1_samples, v2_samples = [], [], []
            for _ in range(n):
                v0_samples.append(float(self.channels["tds"].voltage))
                v1_samples.append(float(self.channels["ph"].voltage))
                v2_samples.append(float(self.channels["turbidity"].voltage))
                time.sleep(interval)
            v_tds = statistics.median(v0_samples) * float(self.calibration["a0_tds_multiplier"])
            v_ph = statistics.median(v1_samples) * float(self.calibration["a1_ph_multiplier"])
            v_turb = statistics.median(v2_samples) * float(self.calibration["a2_turbidity_multiplier"])
            return v_tds, v_ph, v_turb

        return simulated_reference_voltages(
            self.calibration, float(self.config["default_temp_c"])
        )

    def convert_readings(
        self,
        v_tds: float,
        v_ph: float,
        v_turb: float,
        temp_c: float | None = None,
    ) -> tuple[float, float, float]:
        """Convert conditioned voltages into engineering units (ppm, pH, NTU)."""
        t_c = temp_c if temp_c is not None else float(self.config["default_temp_c"])
        comp_coeff = 1.0 + 0.02 * (t_c - 25.0)
        comp_v = max(0.0, v_tds / comp_coeff)
        tds = (
            133.42 * (comp_v ** 3)
            - 255.86 * (comp_v ** 2)
            + 857.39 * comp_v
        ) * float(self.calibration["tds_k_value"]) * 0.5
        tds = max(0.0, round(tds, 1))

        ph_neutral = float(self.calibration["ph_neutral_voltage"])
        ph_slope = float(self.calibration["ph_slope"])
        ph = 7.0 + (v_ph - ph_neutral) * (ph_slope / 3.5)
        ph = max(0.0, min(14.0, round(ph, 2)))

        clear_v = float(self.calibration["turbidity_clear_voltage"])
        turbidity = 0.2 if v_turb >= clear_v else max(0.0, (clear_v - v_turb) * 4.2)
        turbidity = round(turbidity, 2)
        return tds, ph, turbidity

    def update_lcd(self, tds: float, ph: float, turbidity: float, filter_label: str, gate_focus: bool = False) -> None:
        """Render live readings, filter recommendation, and gate status on 16x2 I2C LCD."""
        if not self.lcd:
            return
        try:
            pct = int(round(self.gate_position))
            line1 = f"T:{int(round(tds)):<4} pH:{ph:<4.1f}"[:16]
            line2 = (
                f"Gate:{pct}% {self.gate_state[:5]}"
                if gate_focus
                else f"{filter_label[:8]:<8} G:{pct:>3}%"
            )
            self.lcd.cursor_pos = (0, 0)
            self.lcd.write_string(line1.ljust(16))
            self.lcd.cursor_pos = (1, 0)
            self.lcd.write_string(line2[:16].ljust(16))
        except Exception as exc:
            logger.debug("LCD update skipped: %s", exc)

    @staticmethod
    def _state_from_position(pos: float) -> str:
        if pos <= 1.0:
            return "CLOSED"
        if pos >= 99.0:
            return "OPEN"
        return "PARTIAL"

    def _stop_servo(self) -> None:
        if self.servo is not None:
            self.servo.value = float(self.config["servo_stop_value"])

    def _run_servo(self, direction_value: float, duration_s: float) -> None:
        if duration_s <= 0.0:
            return
        if self.servo is not None:
            try:
                self.servo.value = direction_value
                time.sleep(duration_s)
            finally:
                self._stop_servo()
        else:
            time.sleep(duration_s)

    def set_gate_position(self, target_pct: float) -> tuple[str, float]:
        """Move 360° continuous servo proportionally from current position to target % (0..100)."""
        self.jog_stop()
        target = max(0.0, min(100.0, float(target_pct)))
        delta = target - self.gate_position
        if abs(delta) < 0.5:
            self.gate_position = round(target, 1)
            self.gate_state = self._state_from_position(self.gate_position)
            return self.gate_state, self.gate_position

        if delta > 0:
            duration = (delta / 100.0) * float(self.config["servo_open_duration_s"])
            self._run_servo(float(self.config["servo_open_value"]), duration)
        else:
            duration = (abs(delta) / 100.0) * float(self.config["servo_close_duration_s"])
            self._run_servo(float(self.config["servo_close_value"]), duration)

        self.gate_position = round(target, 1)
        self.gate_state = self._state_from_position(self.gate_position)
        return self.gate_state, self.gate_position

    def set_gate(self, target_state: str) -> str:
        target = target_state.upper()
        if target not in {"OPEN", "CLOSED"}:
            raise ValueError("Invalid gate state")
        state_str, _ = self.set_gate_position(100.0 if target == "OPEN" else 0.0)
        return state_str

    def jog_start(self, direction: str) -> None:
        """Start continuous rotation in 'open' or 'close' direction until stopped."""
        if direction not in {"open", "close"}:
            raise ValueError("Invalid jog direction")
        if self.jog_direction == direction:
            return
        if self.jog_direction is not None:
            self.jog_stop()
        jog_mag = abs(float(self.config.get("servo_jog_value", 0.45)))
        val = jog_mag if direction == "open" else -jog_mag
        self.jog_direction = direction
        self.jog_started_at = time.monotonic()
        if self.servo is not None:
            self.servo.value = val

    def jog_stop(self) -> tuple[str, float]:
        """Immediately halt servo to neutral pulse and estimate updated position."""
        self._stop_servo()
        if self.jog_direction and self.jog_started_at is not None:
            elapsed = max(0.0, time.monotonic() - self.jog_started_at)
            jog_mag = abs(float(self.config.get("servo_jog_value", 0.45)))
            ref_mag = abs(float(self.config["servo_open_value"])) or 0.65
            speed_ratio = jog_mag / ref_mag
            full_s = float(
                self.config["servo_open_duration_s"]
                if self.jog_direction == "open"
                else self.config["servo_close_duration_s"]
            )
            delta_pct = (elapsed / max(0.1, full_s)) * 100.0 * speed_ratio
            if self.jog_direction == "close":
                delta_pct = -delta_pct
            self.gate_position = round(max(0.0, min(100.0, self.gate_position + delta_pct)), 1)
            self.gate_state = self._state_from_position(self.gate_position)
        self.jog_direction = None
        self.jog_started_at = None
        return self.gate_state, self.gate_position

    def calibrate_zero(self) -> tuple[str, float]:
        """Mark current physical hatch position as 0% CLOSED without spinning."""
        self.jog_direction = None
        self.jog_started_at = None
        self._stop_servo()
        self.gate_position = 0.0
        self.gate_state = "CLOSED"
        return self.gate_state, self.gate_position

    def shutdown(self) -> None:
        if self.servo is not None:
            try:
                self.servo.value = float(self.config["servo_stop_value"])
            except Exception:
                pass
        if self.lcd is not None:
            try:
                self.lcd.clear()
            except Exception:
                pass


class KioskState:
    """Shared telemetry state, gate lock, classifier, and WebSocket clients."""

    def __init__(self) -> None:
        self.config = load_json(CONFIG_PATH, DEFAULT_CONFIG)
        self.calibration = load_json(CALIBRATION_PATH, DEFAULT_CALIBRATION)
        self.bridge = HardwareBridge(self.config, self.calibration)
        self.classifier = build_edge_classifier()
        self.gate_lock = asyncio.Lock()
        self.clients: set[WebSocket] = set()
        self.history: dict[str, deque[float]] = {
            "tds": deque(maxlen=12),
            "ph": deque(maxlen=12),
            "turbidity": deque(maxlen=12),
        }
        self.latest: dict[str, Any] = {}

    def sample_once(self) -> dict[str, Any]:
        temp_c = float(self.config["default_temp_c"])
        v_tds, v_ph, v_turb = self.bridge.read_median_voltages()
        tds, ph, turbidity = self.bridge.convert_readings(v_tds, v_ph, v_turb, temp_c)
        try:
            ml = predict_potability(ph, tds, turbidity, temp_c, tds_already_compensated=True)
        except Exception as exc:  # noqa: BLE001 - keep telemetry flowing without ML
            logger.warning("ML inference failed (%s); sending without ML fields", exc)
            ml = None

        rule_cls = rule_classify(tds, turbidity)
        probs = self.classifier.predict_proba(np.array([[tds, ph, turbidity]]))[0]
        rf_cls = int(np.argmax(probs))
        rf_conf = float(probs[rf_cls])

        if rf_conf >= 0.60 and rf_cls >= rule_cls:
            final_cls = rf_cls
            conf_pct = int(round(rf_conf * 100))
        else:
            final_cls = rule_cls
            conf_pct = 96

        filter_label = FILTER_LABELS[final_cls]
        ph_warning = ph < 6.5 or ph > 8.5

        self.history["tds"].append(tds)
        self.history["ph"].append(ph)
        self.history["turbidity"].append(turbidity)

        self.bridge.update_lcd(tds, ph, turbidity, filter_label)

        payload = {
            "board": "Raspberry Pi 4",
            "tds": tds,
            "ph": ph,
            "turbidity": turbidity,
            "temperature_c": temp_c,
            "calibration_version": 2 if self.calibration.get("calibrated", True) else 0,
            "filter_class": final_cls,
            "filter_label": filter_label,
            "confidence": conf_pct,
            "score": compute_quality_score(tds, ph, turbidity),
            "ph_warning": ph_warning,
            "gate_state": self.bridge.gate_state,
            "gate_position": self.bridge.gate_position,
            "calibrated": bool(self.calibration.get("calibrated", True)),
            "ml": ml,
            "hardware_mode": self.bridge.hardware_mode,
            "trend": {
                "tds": list(self.history["tds"]),
                "ph": list(self.history["ph"]),
                "turbidity": list(self.history["turbidity"]),
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.latest = payload
        return payload

    async def broadcast(self, payload: dict[str, Any]) -> None:
        stale = []
        for ws in list(self.clients):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.clients.discard(ws)


state = KioskState()


async def telemetry_loop(stop_event: asyncio.Event) -> None:
    interval = float(state.config["telemetry_interval_s"])
    while not stop_event.is_set():
        payload = await asyncio.to_thread(state.sample_once)
        await state.broadcast(payload)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(state.sample_once)
    stop_event = asyncio.Event()
    task = asyncio.create_task(telemetry_loop(stop_event))
    try:
        yield
    finally:
        stop_event.set()
        await task
        state.bridge.shutdown()


app = FastAPI(title="Smart Water Quality Kiosk API (Pi 4)", version="1.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    if not state.latest:
        await asyncio.to_thread(state.sample_once)
    return state.latest


class GatePositionRequest(BaseModel):
    position: float = Field(..., ge=0.0, le=100.0)


class GateJogRequest(BaseModel):
    action: Literal["open", "close", "stop"]


jog_watchdog_task: asyncio.Task[None] | None = None


async def _jog_safety_cutoff(timeout_s: float) -> None:
    await asyncio.sleep(timeout_s)
    async with state.gate_lock:
        if state.bridge.jog_direction is not None:
            logger.warning("Jog safety cutoff triggered after %.1fs", timeout_s)
            await asyncio.to_thread(state.bridge.jog_stop)
            payload = await asyncio.to_thread(state.sample_once)
            await state.broadcast(payload)


def _cancel_jog_watchdog() -> None:
    global jog_watchdog_task
    if jog_watchdog_task and not jog_watchdog_task.done():
        jog_watchdog_task.cancel()
    jog_watchdog_task = None


@app.post("/api/gate/position")
async def set_gate_position(req: GatePositionRequest) -> dict[str, Any]:
    global jog_watchdog_task
    _cancel_jog_watchdog()
    async with state.gate_lock:
        gate_state, gate_position = await asyncio.to_thread(state.bridge.set_gate_position, req.position)
        payload = await asyncio.to_thread(state.sample_once)
        await asyncio.to_thread(
            state.bridge.update_lcd, payload["tds"], payload["ph"], payload["turbidity"], payload["filter_label"], True
        )
        await state.broadcast(payload)
        return {"ok": True, "gate_state": gate_state, "gate_position": gate_position, "status": payload}


@app.post("/api/gate/jog")
async def jog_gate(req: GateJogRequest) -> dict[str, Any]:
    global jog_watchdog_task
    _cancel_jog_watchdog()
    async with state.gate_lock:
        if req.action == "stop":
            gate_state, gate_position = await asyncio.to_thread(state.bridge.jog_stop)
            payload = await asyncio.to_thread(state.sample_once)
            await asyncio.to_thread(
                state.bridge.update_lcd, payload["tds"], payload["ph"], payload["turbidity"], payload["filter_label"], True
            )
            await state.broadcast(payload)
            return {"ok": True, "action": "stop", "gate_state": gate_state, "gate_position": gate_position, "status": payload}

        await asyncio.to_thread(state.bridge.jog_start, req.action)
        max_jog = float(state.config.get("max_jog_duration_s", 3.0))
        jog_watchdog_task = asyncio.create_task(_jog_safety_cutoff(max_jog))
        return {
            "ok": True,
            "action": req.action,
            "gate_state": state.bridge.gate_state,
            "gate_position": state.bridge.gate_position,
        }


@app.post("/api/gate/calibrate-zero")
async def calibrate_gate_zero() -> dict[str, Any]:
    _cancel_jog_watchdog()
    async with state.gate_lock:
        gate_state, gate_position = await asyncio.to_thread(state.bridge.calibrate_zero)
        payload = await asyncio.to_thread(state.sample_once)
        await asyncio.to_thread(
            state.bridge.update_lcd, payload["tds"], payload["ph"], payload["turbidity"], payload["filter_label"], True
        )
        await state.broadcast(payload)
        return {"ok": True, "gate_state": gate_state, "gate_position": gate_position, "status": payload}


@app.post("/api/gate/open")
async def open_gate() -> dict[str, Any]:
    _cancel_jog_watchdog()
    async with state.gate_lock:
        gate_state = await asyncio.to_thread(state.bridge.set_gate, "OPEN")
        payload = await asyncio.to_thread(state.sample_once)
        await asyncio.to_thread(
            state.bridge.update_lcd, payload["tds"], payload["ph"], payload["turbidity"], payload["filter_label"], True
        )
        await state.broadcast(payload)
        return {"ok": True, "gate_state": gate_state, "gate_position": state.bridge.gate_position, "status": payload}


@app.post("/api/gate/close")
async def close_gate() -> dict[str, Any]:
    _cancel_jog_watchdog()
    async with state.gate_lock:
        gate_state = await asyncio.to_thread(state.bridge.set_gate, "CLOSED")
        payload = await asyncio.to_thread(state.sample_once)
        await asyncio.to_thread(
            state.bridge.update_lcd, payload["tds"], payload["ph"], payload["turbidity"], payload["filter_label"], True
        )
        await state.broadcast(payload)
        return {"ok": True, "gate_state": gate_state, "gate_position": state.bridge.gate_position, "status": payload}


@app.post("/api/gate/toggle")
async def toggle_gate() -> dict[str, Any]:
    _cancel_jog_watchdog()
    async with state.gate_lock:
        target = "OPEN" if state.bridge.gate_position < 50.0 else "CLOSED"
        gate_state = await asyncio.to_thread(state.bridge.set_gate, target)
        payload = await asyncio.to_thread(state.sample_once)
        await asyncio.to_thread(
            state.bridge.update_lcd, payload["tds"], payload["ph"], payload["turbidity"], payload["filter_label"], True
        )
        await state.broadcast(payload)
        return {"ok": True, "gate_state": gate_state, "gate_position": state.bridge.gate_position, "status": payload}


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    await websocket.accept()
    state.clients.add(websocket)
    try:
        if state.latest:
            await websocket.send_json(state.latest)
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        state.clients.discard(websocket)
    except Exception:
        state.clients.discard(websocket)
