#!/usr/bin/env python3
"""Live ADS1115 diagnostics + one-shot recalibration on the Raspberry Pi 5.

Run from ~/water_kiosk with the probes submerged in the reference bottled
mineral water (label: 127 ppm TDS, pH ~7.3, clear):

    venv/bin/python diagnose_calibrate.py            # read-only report
    venv/bin/python diagnose_calibrate.py --apply    # write calibration v2, restart, verify

Or in one go (also checks the Edge AI client/model):
    bash fix_pi.sh

What --apply does:
  1. Audits deployed files, the systemd unit and stray sensor_client.py processes.
  2. Stops the service (and any stray clients), reads 15 raw ADS1115 samples.
  3. Solves tds_k_value (temperature compensated), ph_neutral_voltage and
     turbidity_clear_voltage from the live medians and checks that each formula
     still responds to voltage changes in both directions.
  4. Backs up calibration.json, writes version 2 atomically, restarts
     aqua-edge-sensor.service, shows recent journal lines and checks the cloud.

A channel whose voltage is flatlined or pinned to a supply rail is NOT
calibrated (a stuck/dried-out probe would only produce a fake "perfect"
reading); the script warns loudly and asks for a wiring/probe fix first.
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import sensor_client as sc  # noqa: E402  (same folder, reuses the conversion math)

SERVICE_NAME = "aqua-edge-sensor.service"
DEFAULT_SAMPLES = 15
DEFAULT_INTERVAL_S = 0.02
TARGET_TDS_PPM = 127.0
TARGET_PH = 7.3
CALIBRATION_VERSION = 2
POST_RESTART_WAIT_S = 9.0

# Electrical health thresholds on the RAW ADS1115 voltage (before x2 dividers).
RAW_RAIL_LOW_V = 0.03      # pinned at/near ground
RAW_RAIL_HIGH_V = 3.27     # pinned at/near the 3.3 V supply
FLATLINE_P2P_V = 0.0005    # 0.5 mV peak-to-peak across 15 samples -> stuck
LOW_NOISE_P2P_V = 0.002    # 2 mV -> warn (probe may be stuck/dried) but allow
PH_LOW_RAW_WARN_V = 0.15   # pH divider output far below the ~0.8-1.5 V expected
PH_HIGH_RAW_WARN_V = 3.10

CHANNEL_NAMES = ("tds", "ph", "turbidity")
MULTIPLIER_KEYS = {
    "tds": "a0_tds_multiplier",
    "ph": "a1_ph_multiplier",
    "turbidity": "a2_turbidity_multiplier",
}
CALIBRATION_FIELDS = {
    "tds": "tds_k_value",
    "ph": "ph_neutral_voltage",
    "turbidity": "turbidity_clear_voltage",
}


@dataclass
class ChannelReadings:
    raw: list[float]
    median: float
    mean: float
    stdev: float
    vmin: float
    vmax: float
    p2p: float
    unique: int
    conditioned_median: float


@dataclass
class ChannelHealth:
    status: str  # ok | flatline | rail_low | rail_high
    blocking: bool
    warnings: list[str]


def _multiplier(calibration: dict[str, Any], channel: str) -> float:
    default = float(sc.DEFAULT_CALIBRATION[MULTIPLIER_KEYS[channel]])
    try:
        value = float(calibration.get(MULTIPLIER_KEYS[channel], default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value > 0 else default


def summarize_channel(channel: str, values: list[float], calibration: dict[str, Any]) -> ChannelReadings:
    samples = [float(v) for v in values]
    if not samples:
        raise ValueError(f"no samples for {channel}")
    if not all(math.isfinite(v) for v in samples):
        raise ValueError(f"non-finite voltage sample in {channel}")
    n = len(samples)
    median = statistics.median(samples)
    vmin, vmax = min(samples), max(samples)
    return ChannelReadings(
        raw=samples,
        median=median,
        mean=statistics.fmean(samples),
        stdev=statistics.stdev(samples) if n > 1 else 0.0,
        vmin=vmin,
        vmax=vmax,
        p2p=vmax - vmin,
        unique=len(set(samples)),
        conditioned_median=median * _multiplier(calibration, channel),
    )


def analyze_channels(raw: dict[str, list[float]], calibration: dict[str, Any]) -> tuple[dict[str, ChannelReadings], dict[str, ChannelHealth]]:
    channels: dict[str, ChannelReadings] = {}
    healths: dict[str, ChannelHealth] = {}
    for channel in CHANNEL_NAMES:
        readings = summarize_channel(channel, raw[channel], calibration)
        channels[channel] = readings
        healths[channel] = assess_channel(channel, readings)
    return channels, healths


def assess_channel(channel: str, r: ChannelReadings) -> ChannelHealth:
    label = {"tds": "TDS", "ph": "pH", "turbidity": "Turbidity"}[channel]
    warnings: list[str] = []
    status = "ok"
    blocking = False
    if r.median <= RAW_RAIL_LOW_V:
        status, blocking = "rail_low", True
        warnings.append(
            f"{label} channel is pinned at the ground rail: raw median {r.median:.5f} V, p2p {r.p2p * 1000:.2f} mV."
        )
    elif r.median >= RAW_RAIL_HIGH_V:
        status, blocking = "rail_high", True
        warnings.append(
            f"{label} channel is pinned at the supply rail: raw median {r.median:.5f} V, p2p {r.p2p * 1000:.2f} mV."
        )
    elif r.p2p < FLATLINE_P2P_V or r.unique <= 1:
        status, blocking = "flatline", True
        warnings.append(
            f"{label} channel is flatlined: raw median {r.median:.5f} V, p2p {r.p2p * 1000:.2f} mV over {len(r.raw)} samples."
        )

    if blocking:
        if channel == "ph":
            warnings.append(
                "pH probe looks electrically stuck or dried out. Check the BNC connector, the 10k/10k divider and wiring, "
                "and soak the glass bulb in storage solution (or pH 4 buffer) before recalibrating."
            )
    else:
        if r.p2p < LOW_NOISE_P2P_V:
            warnings.append(
                f"{label} variation is very low (p2p {r.p2p * 1000:.2f} mV); verify the probe is live and immersed before trusting the calibration."
            )
        if channel == "ph":
            if r.median < PH_LOW_RAW_WARN_V:
                warnings.append(
                    f"pH raw voltage is very close to ground ({r.median:.5f} V); check probe hydration, BNC connection and divider wiring."
                )
            elif r.median > PH_HIGH_RAW_WARN_V:
                warnings.append(
                    f"pH raw voltage is near the supply rail ({r.median:.5f} V); check probe/wiring."
                )
    return ChannelHealth(status=status, blocking=blocking, warnings=warnings)

def build_proposal(
    calibration: dict[str, Any],
    channels: dict[str, ChannelReadings],
    healths: dict[str, ChannelHealth],
    temp_c: float = 25.0,
    target_tds: float = TARGET_TDS_PPM,
    target_ph: float = TARGET_PH,
) -> dict[str, Any]:
    """Solve calibration v2 from the measured medians; never touches blocked channels."""
    old_cal = dict(calibration)
    new_cal = dict(calibration)
    updates: dict[str, tuple[float, float]] = {}
    skipped: dict[str, str] = {}

    def old_value(field: str) -> float:
        try:
            return float(old_cal.get(field, 0.0))
        except (TypeError, ValueError):
            return 0.0

    # TDS: tds = cubic(v / comp_coeff) * tds_k * 0.5 -> solve tds_k for the target.
    if healths["tds"].blocking:
        skipped["tds"] = f"channel {healths['tds'].status}"
    else:
        comp_coeff = 1.0 + 0.02 * (temp_c - 25.0)
        comp_v = max(0.0, channels["tds"].conditioned_median / comp_coeff)
        base = (133.42 * comp_v**3 - 255.86 * comp_v**2 + 857.39 * comp_v) * 0.5
        if base <= 1e-6:
            skipped["tds"] = "voltage too close to zero for the TDS curve"
        else:
            new_k = round(target_tds / base, 6)
            updates["tds_k_value"] = (old_value("tds_k_value"), new_k)
            new_cal["tds_k_value"] = new_k

    # pH: pH = 7 + (v - neutral) * slope / 3.5 -> solve neutral for the target.
    if healths["ph"].blocking:
        skipped["ph"] = f"channel {healths['ph'].status}"
    else:
        try:
            slope = float(old_cal.get("ph_slope", -5.7))
        except (TypeError, ValueError):
            slope = -5.7
        if not (math.isfinite(slope) and slope < 0 and 0.5 <= abs(slope) <= 20.0):
            skipped["ph"] = f"unsupported ph_slope ({slope!r}); expected a negative value around -5.7"
        else:
            neutral = round(channels["ph"].conditioned_median - (target_ph - 7.0) * 3.5 / slope, 6)
            if not 0.0 <= neutral <= 7.0:
                skipped["ph"] = f"computed ph_neutral_voltage {neutral:.3f} V is outside 0..7 V"
            else:
                updates["ph_neutral_voltage"] = (old_value("ph_neutral_voltage"), neutral)
                new_cal["ph_neutral_voltage"] = neutral

    # Turbidity: clear water voltage = median now; anything lower reads (clear - v) * 4.2.
    if healths["turbidity"].blocking:
        skipped["turbidity"] = f"channel {healths['turbidity'].status}"
    else:
        clear = channels["turbidity"].conditioned_median
        updates["turbidity_clear_voltage"] = (old_value("turbidity_clear_voltage"), clear)
        new_cal["turbidity_clear_voltage"] = clear

    new_cal["calibrated"] = True
    new_cal["calibration_version"] = CALIBRATION_VERSION
    new_cal["notes"] = (
        f"Live-calibrated on the Pi in bottled mineral water (target TDS {target_tds:g} ppm, "
        f"pH {target_ph:g}, clear) at {temp_c:g} C."
    )
    new_cal["last_calibration"] = {
        "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference": f"bottled mineral water: TDS {target_tds:g} ppm, pH {target_ph:g}, clear",
        "temperature_c": temp_c,
        "raw_median_v": {k: round(channels[k].median, 6) for k in CHANNEL_NAMES},
        "conditioned_median_v": {k: round(channels[k].conditioned_median, 6) for k in CHANNEL_NAMES},
        "applied": {k: k not in skipped for k in CHANNEL_NAMES},
    }

    v_tds = channels["tds"].conditioned_median
    v_ph = channels["ph"].conditioned_median
    v_turb = channels["turbidity"].conditioned_median
    predicted = sc.convert_readings(v_tds, v_ph, v_turb, new_cal, temp_c)
    previous = sc.convert_readings(v_tds, v_ph, v_turb, old_cal, temp_c)

    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    def convert(tds_v: float | None = None, ph_v: float | None = None, turb_v: float | None = None) -> tuple[float, float, float]:
        return sc.convert_readings(
            v_tds if tds_v is None else tds_v,
            v_ph if ph_v is None else ph_v,
            v_turb if turb_v is None else turb_v,
            new_cal,
            temp_c,
        )

    if "tds_k_value" in updates:
        check("TDS target", abs(predicted[0] - target_tds) <= 0.15,
              f"{predicted[0]:.1f} ppm vs target {target_tds:g} ppm (temperature compensation at {temp_c:g} C)")
        lo = convert(tds_v=max(0.0, v_tds - 0.05))[0]
        hi = convert(tds_v=v_tds + 0.05)[0]
        check("TDS responds to voltage (up and down)", lo < predicted[0] < hi,
              f"V-0.05 -> {lo:.1f} ppm, median -> {predicted[0]:.1f} ppm, V+0.05 -> {hi:.1f} ppm")

    if "ph_neutral_voltage" in updates:
        check("pH target", abs(predicted[1] - target_ph) <= 0.011,
              f"{predicted[1]:.2f} vs target {target_ph:g}")
        up = convert(ph_v=v_ph + 0.1)[1]
        down = convert(ph_v=v_ph - 0.1)[1]
        check("pH responds to voltage (negative slope)", up < predicted[1] < down,
              f"V-0.10 -> pH {down:.2f}, median -> {predicted[1]:.2f}, V+0.10 -> pH {up:.2f}")
        clamp_low = convert(ph_v=v_ph + 50.0)[1]
        clamp_high = convert(ph_v=v_ph - 50.0)[1]
        check("pH physical clamping 0.0-14.0", clamp_low == 0.0 and clamp_high == 14.0,
              f"extreme voltages clamp to {clamp_low:.2f} and {clamp_high:.2f}")

    if "turbidity_clear_voltage" in updates:
        check("Turbidity clear target <= 0.5 NTU", 0.0 <= predicted[2] <= 0.5,
              f"{predicted[2]:.2f} NTU at the clear-water median")
        murkier = convert(turb_v=max(0.0, v_turb - 0.1))[2]
        clearer = convert(turb_v=v_turb + 0.1)[2]
        check("Turbidity responds to voltage (more turbid as V drops)", 0.0 <= clearer <= predicted[2] < murkier,
              f"V-0.10 -> {murkier:.2f} NTU, median -> {predicted[2]:.2f} NTU, V+0.10 -> {clearer:.2f} NTU (clear floor)")

    return {
        "new_calibration": new_cal,
        "old_calibration": old_cal,
        "updates": updates,
        "skipped": skipped,
        "predicted": predicted,
        "previous": previous,
        "checks": checks,
        "all_checks_passed": all(c["passed"] for c in checks),
        "ok": all(c["passed"] for c in checks) and not skipped,
    }


def write_calibration(path: Path, new_calibration: dict[str, Any]) -> Path | None:
    """Back up the old file, write atomically, and verify it parses back as v2."""
    path = Path(path)
    backup: Path | None = None
    if path.exists():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        candidate = path.with_name(f"{path.name}.bak-{stamp}")
        n = 1
        while candidate.exists():
            candidate = path.with_name(f"{path.name}.bak-{stamp}-{n}")
            n += 1
        shutil.copy2(path, candidate)
        backup = candidate
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(new_calibration, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if loaded.get("calibration_version") != CALIBRATION_VERSION:
        raise RuntimeError("calibration.json verification failed after write")
    return backup

def sensor_client_supports_v2(path: Path) -> bool:
    """True only when the deployed client sends calibration_version and ML fields."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return "calibration_version" in text and "predict_potability" in text


def audit_deployment(calib_path: Path) -> dict[str, Any]:
    lines: list[str] = []
    required = [
        "sensor_client.py",
        "ml_predict.py",
        "models/logistic_regression.joblib",
        "models/logistic_weights.npz",
        "models/model_metadata.json",
    ]
    files_ok = True
    for rel in required:
        p = BASE_DIR / rel
        if p.is_file():
            lines.append(f"file {rel}: OK ({p.stat().st_size} bytes)")
        else:
            lines.append(f"file {rel}: MISSING")
            files_ok = False
    new_client = sensor_client_supports_v2(BASE_DIR / "sensor_client.py")
    lines.append(f"sensor_client.py sends calibration_version + ML: {'yes' if new_client else 'NO (outdated client)'}")
    try:
        cal = json.loads(calib_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        lines.append(f"calibration.json: unreadable or missing ({exc}) -> defaults would be used")
    else:
        lines.append(
            f"calibration.json: version={cal.get('calibration_version')} calibrated={cal.get('calibrated')} "
            f"tds_k={cal.get('tds_k_value')} ph_neutral={cal.get('ph_neutral_voltage')} "
            f"turb_clear={cal.get('turbidity_clear_voltage')}"
        )
    try:
        from ml_predict import predict_potability

        r = predict_potability(7.3, 127.0, 0.5, 25.0)
        ml_line = (
            f"ml_predict: OK ({r.get('ml_source')}, P={r.get('ml_prob_potable')}, "
            f"confidence={r.get('ml_confidence')}%, band={r.get('band')}, safe={r.get('safe')})"
        )
        ml_ok = True
    except Exception as exc:  # noqa: BLE001
        ml_line = f"ml_predict: FAILED ({exc})"
        ml_ok = False
    return {"lines": lines, "ml": ml_line, "deployment_ready": files_ok and new_client and ml_ok}


def _run(cmd: list[str], timeout: float = 25.0) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None


def _systemctl_available() -> bool:
    return shutil.which("systemctl") is not None


def unit_installed(service: str) -> bool:
    if not _systemctl_available():
        return False
    r = _run(["systemctl", "cat", service], timeout=10)
    return bool(r and r.returncode == 0)


def service_info(service: str) -> dict[str, Any] | None:
    if not _systemctl_available():
        return None
    r = _run(["systemctl", "show", "-p", "MainPID", "-p", "ActiveState", "-p", "SubState", service], timeout=10)
    if not r or r.returncode != 0:
        return None
    props: dict[str, str] = {}
    for line in r.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            props[key.strip()] = value.strip()
    if not props:
        return None
    try:
        main_pid = int(props.get("MainPID") or 0)
    except ValueError:
        main_pid = 0
    return {"main_pid": main_pid, "active": props.get("ActiveState", "unknown"), "sub": props.get("SubState", "")}


def systemctl_action(action: str, service: str) -> tuple[bool, str]:
    base = ["systemctl", action, service]
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    attempts: list[list[str]] = [base] if is_root else []
    if shutil.which("sudo"):
        if not is_root:
            attempts.append(["sudo", "-n", *base])
            attempts.append(["sudo", *base])
    attempts.append(base)
    last_err = "systemctl unavailable"
    for cmd in attempts:
        r = _run(cmd, timeout=40)
        if r is None:
            last_err = f"{' '.join(cmd)} could not run"
            continue
        if r.returncode == 0:
            return True, ""
        last_err = (r.stderr or r.stdout or f"exit {r.returncode}").strip()
    return False, last_err


def list_sensor_processes() -> list[dict[str, Any]]:
    """Find running sensor_client.py processes from /proc (Linux/Pi)."""
    procs: list[dict[str, Any]] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return procs
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == os.getpid():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        cmd = " ".join(part.decode("utf-8", "replace") for part in raw.split(b"\x00") if part)
        if "sensor_client.py" in cmd:
            procs.append({"pid": pid, "cmd": cmd})
    return sorted(procs, key=lambda p: p["pid"])


def print_process_audit(service: str, present: bool, state: dict[str, Any] | None, procs: list[dict[str, Any]], prefix: str = "  ") -> list[dict[str, Any]]:
    if not present:
        print(f"{prefix}service {service}: not installed here (systemd unit not found)")
    elif state:
        print(f"{prefix}service {service}: active={state['active']} sub={state['sub']} main_pid={state['main_pid']}")
    else:
        print(f"{prefix}service {service}: state unavailable")
    main_pid = int(state.get("main_pid") or 0) if state else 0
    if not procs:
        print(f"{prefix}sensor_client.py processes: none")
    else:
        print(f"{prefix}sensor_client.py processes: {len(procs)}")
        for p in procs:
            tag = "systemd MainPID" if p["pid"] == main_pid else "OUTSIDE systemd (stray/old)"
            print(f"{prefix}  PID {p['pid']} [{tag}]: {p['cmd']}")
    strays = [p for p in procs if p["pid"] != main_pid]
    if main_pid and present and procs and not any(p["pid"] == main_pid for p in procs):
        print(f"{prefix}WARNING: systemd MainPID {main_pid} is not a sensor_client.py process; service may be running something else.")
    if strays:
        print(f"{prefix}WARNING: {len(strays)} sensor_client.py process(es) outside systemd keep pushing old readings; --apply stops them.")
    return strays


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def terminate_processes(pids: list[int], grace_s: float = 3.0) -> tuple[list[int], list[int]]:
    terminated: list[int] = []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
            terminated.append(pid)
        except OSError:
            pass
    deadline = time.monotonic() + grace_s
    remaining = [pid for pid in terminated if _pid_alive(pid)]
    while remaining and time.monotonic() < deadline:
        time.sleep(0.1)
        remaining = [pid for pid in remaining if _pid_alive(pid)]
    forced: list[int] = []
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
            forced.append(pid)
        except OSError:
            pass
    return terminated, forced


def collect_raw_samples(config: dict[str, Any], count: int, interval: float, fixture: str | None = None) -> dict[str, list[float]]:
    if fixture:
        data = json.loads(Path(fixture).read_text(encoding="utf-8"))
        raw = data.get("raw", data)
        out: dict[str, list[float]] = {}
        for channel in CHANNEL_NAMES:
            if channel not in raw or not isinstance(raw[channel], list):
                raise ValueError(f"fixture is missing a raw[{channel!r}] list")
            out[channel] = [float(v) for v in raw[channel]]
        lengths = {len(v) for v in out.values()}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("fixture channels must have the same non-zero length")
        return out

    channels = sc.init_ads_channels(config)
    out = {channel: [] for channel in CHANNEL_NAMES}
    for i in range(count):
        out["tds"].append(float(channels["tds"].voltage))
        out["ph"].append(float(channels["ph"].voltage))
        out["turbidity"].append(float(channels["turbidity"].voltage))
        if i < count - 1:
            time.sleep(interval)
    return out


def journal_lines(service: str, lines: int = 20, since_epoch: float | None = None) -> list[str]:
    base = ["journalctl", "-u", service, "--no-pager", "-n", str(lines)]
    if since_epoch is not None:
        base = ["journalctl", "-u", service, "--no-pager", "--since", f"@{int(since_epoch)}", "-n", str(lines)]
    cmds = [base]
    if shutil.which("sudo"):
        cmds.append(["sudo", "-n", *base])
    for cmd in cmds:
        r = _run(cmd, timeout=20)
        if r and r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()
    return []


def cloud_latest(api_url: str) -> dict[str, Any] | None:
    if not api_url or "/ingest" not in api_url:
        return {"error": "API_URL does not end in /ingest"}
    latest_url = api_url.rsplit("/ingest", 1)[0] + "/latest"
    req = urllib.request.Request(latest_url, method="GET")
    try:
        with sc._open(req, timeout=8) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}

def print_raw_report(raw: dict[str, list[float]], channels: dict[str, ChannelReadings], calibration: dict[str, Any]) -> None:
    n = len(raw["tds"])
    print("  #    A0 TDS (V)   A1 pH (V)   A2 Turb (V)")
    for i in range(n):
        print(f"  {i + 1:<3}  {raw['tds'][i]:>10.5f}   {raw['ph'][i]:>10.5f}   {raw['turbidity'][i]:>10.5f}")
    for key, label in (("tds", "TDS (A0)"), ("ph", "pH (A1)"), ("turbidity", "Turbidity (A2)")):
        r = channels[key]
        print(
            f"  {label}: median={r.median:.5f} V  mean={r.mean:.5f} V  std={r.stdev:.5f} V  "
            f"min={r.vmin:.5f} V  max={r.vmax:.5f} V  p2p={r.p2p * 1000:.2f} mV"
        )
    m = {k: _multiplier(calibration, k) for k in CHANNEL_NAMES}
    print(
        f"  conditioned medians (x{m['tds']:g}, x{m['ph']:g}, x{m['turbidity']:g}): "
        f"TDS={channels['tds'].conditioned_median:.5f} V  pH={channels['ph'].conditioned_median:.5f} V  "
        f"Turbidity={channels['turbidity'].conditioned_median:.5f} V"
    )


def print_proposal(proposal: dict[str, Any], channels: dict[str, ChannelReadings]) -> None:
    labels = {
        "tds_k_value": ("TDS ", "tds"),
        "ph_neutral_voltage": ("pH  ", "ph"),
        "turbidity_clear_voltage": ("Turb", "turbidity"),
    }
    for field, (old, new) in proposal["updates"].items():
        tag, key = labels[field]
        r = channels[key]
        print(f"  {tag} {field}: {old:.6f} -> {new:.6f}  (raw median {r.median:.5f} V, conditioned {r.conditioned_median:.5f} V)")
    for key, reason in proposal["skipped"].items():
        print(f"  {key} SKIPPED ({reason}) — keeping existing constants; fix the probe/wiring first")
    pred, prev = proposal["predicted"], proposal["previous"]
    print(f"  predicted at measured medians: TDS {pred[0]:.1f} ppm, pH {pred[1]:.2f}, turbidity {pred[2]:.2f} NTU")
    print(f"  old calibration gave:         TDS {prev[0]:.1f} ppm, pH {prev[1]:.2f}, turbidity {prev[2]:.2f} NTU")
    for c in proposal["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: {c['detail']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live ADS1115 diagnostics + recalibration against bottled mineral water (calibration_version 2)."
    )
    parser.add_argument("--apply", action="store_true", help="write calibration.json (v2), restart the service and verify")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="consecutive ADS1115 samples per channel")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S, help="seconds between samples")
    parser.add_argument("--tds-ppm", type=float, default=TARGET_TDS_PPM, help="reference TDS of the bottled mineral water")
    parser.add_argument("--ph", type=float, default=TARGET_PH, help="reference pH of the bottled mineral water")
    parser.add_argument("--service", default=SERVICE_NAME, help="systemd unit name")
    parser.add_argument("--calibration", default=None, help="path to calibration.json (default: next to this script)")
    parser.add_argument("--config", default=None, help="path to config.json (default: next to this script)")
    parser.add_argument("--fixture", default=None, help="JSON file with raw voltages instead of ADS1115 (offline tests)")
    parser.add_argument("--api-url", default=None, help="ingest URL used for the cloud check (default: .env / API_URL)")
    parser.add_argument("--no-cloud-check", action="store_true", help="skip the /api/sensors/latest verification")
    parser.add_argument("--no-service", action="store_true", help="do not touch systemd or running processes (tests)")
    parser.add_argument("--wait", type=float, default=POST_RESTART_WAIT_S, help="seconds to wait after restart before checking")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    calib_path = Path(args.calibration).resolve() if args.calibration else BASE_DIR / "calibration.json"
    config_path = Path(args.config).resolve() if args.config else BASE_DIR / "config.json"
    service = args.service
    samples = max(1, int(args.samples))
    use_service = (not args.no_service) and unit_installed(service)

    print("AQUA-EDGE live ADC diagnostics + reference-water recalibration")
    print(f"  app dir: {BASE_DIR}")
    print(f"  calibration: {calib_path}")
    print(f"  mode: {'APPLY (write calibration.json + restart service)' if args.apply else 'READ-ONLY report (no files written)'}")
    print(f"  targets: TDS {args.tds_ppm:g} ppm, pH {args.ph:g}, clear water (<= 0.5 NTU)")

    # [1/4] deployment, service and process audit
    print("\n[1/4] Deployment + process audit")
    deployment = audit_deployment(calib_path)
    for line in deployment["lines"]:
        print("  " + line)
    print("  " + deployment["ml"])
    if args.apply and not deployment["deployment_ready"]:
        print("  ERROR: the deployed client/model is outdated or incomplete; run 'bash deploy_ml.sh' first.")
        print("         Refusing to write calibration_version 2 because an old client would be legacy-calibrated twice.")
        return 1

    unit_present = unit_installed(service)
    print_process_audit(service, unit_present, service_info(service) if unit_present else None, list_sensor_processes())

    service_stopped = False
    if args.apply and use_service:
        def _restore_service_on_exit() -> None:
            if service_stopped:
                print(f"  WARNING: restoring {service} after an interrupted run...")
                systemctl_action("start", service)

        atexit.register(_restore_service_on_exit)
        print(f"  stopping {service} and stray sensor_client.py processes for clean readings...")
        ok, err = systemctl_action("stop", service)
        if not ok:
            print(f"  WARNING: could not stop {service} via systemctl ({err}); will terminate its processes directly")
        service_stopped = True
        time.sleep(0.5)
        leftovers = list_sensor_processes()
        if leftovers:
            pids = [p["pid"] for p in leftovers]
            terminated, forced = terminate_processes(pids)
            print(f"  terminated sensor_client.py PID(s): {terminated}" + (f" (SIGKILL: {forced})" if forced else ""))
            time.sleep(0.3)

    # [2/4] raw ADS1115 readings
    config = sc.load_json(config_path, sc.DEFAULT_CONFIG)
    calibration = sc.load_json(calib_path, sc.DEFAULT_CALIBRATION)
    temp_c = float(config.get("default_temp_c", 25.0))
    print(f"\n[2/4] Raw ADS1115 readings ({samples} samples, {args.interval * 1000:.0f} ms apart)")
    try:
        raw = collect_raw_samples(config, samples, args.interval, fixture=args.fixture)
        channels, healths = analyze_channels(raw, calibration)
    except BaseException as exc:  # noqa: BLE001 - restore the service on Ctrl-C too
        if args.apply and use_service:
            systemctl_action("start", service)
            service_stopped = False
        if isinstance(exc, KeyboardInterrupt):
            print("\n  Interrupted while reading ADS1115; service restored, nothing written.")
            return 130
        print(f"  ERROR: could not read ADS1115: {exc}")
        print("  Check I2C (sudo i2cdetect -y 1), ADS1115 wiring and the venv packages, then rerun.")
        return 1
    print_raw_report(raw, channels, calibration)
    warnings = [w for h in healths.values() for w in h.warnings]
    for warning in warnings:
        print(f"  WARNING: {warning}")
    if not warnings:
        print("  all three channels vary and sit off the rails (electrically responsive)")

    # [3/4] proposal + dynamic checks
    proposal = build_proposal(calibration, channels, healths, temp_c, args.tds_ppm, args.ph)
    print(f"\n[3/4] Calibration proposal (reference: TDS {args.tds_ppm:g} ppm, pH {args.ph:g}, clear water; temp {temp_c:g} C)")
    print_proposal(proposal, channels)

    if not args.apply:
        print("\nRead-only report finished; calibration.json was NOT modified.")
        print("Rerun with --apply (or run 'bash fix_pi.sh') to write calibration v2, restart and verify.")
        return 2 if proposal["skipped"] else 0

    # [4/4] write + restart + verify
    print("\n[4/4] Write calibration.json + restart + verify")
    if not proposal["updates"]:
        print("  No channel could be calibrated; nothing was written.")
        if use_service:
            ok, _ = systemctl_action("restart", service)
            service_stopped = not ok
        return 2
    backup = write_calibration(calib_path, proposal["new_calibration"])
    print(f"  wrote {calib_path} (calibration_version=2, calibrated=true)")
    print(f"  backup: {backup if backup else 'none (no previous calibration.json)'}")
    print("  new constants: " + ", ".join(f"{field}={new:.6f}" for field, (_, new) in proposal["updates"].items()))

    t_restart = time.time()
    service_ok: bool | None = None
    service_active = False
    journal_errors: list[str] = []
    strays_after: list[dict[str, Any]] = []
    pushed: list[str] = []
    saw_ml = False
    if use_service:
        ok, err = systemctl_action("restart", service)
        service_ok = ok
        if not ok:
            print(f"  ERROR: could not restart {service}: {err}")
            print(f"  run manually: sudo systemctl restart {service}")
        else:
            service_stopped = False
        time.sleep(max(0.0, args.wait))
        state = service_info(service)
        if state:
            service_active = state["active"] == "active"
            print(f"  service: active={state['active']} sub={state['sub']} main_pid={state['main_pid']}")
            if not service_active:
                print(f"  ERROR: {service} is not active after restart (active={state['active']} sub={state['sub']})")
        procs = list_sensor_processes()
        strays_after = print_process_audit(service, unit_present, state, procs)
        lines = journal_lines(service, 20)
        print(f"  journalctl -u {service} -n 20 --no-pager:")
        for line in lines:
            print("    " + line)
        recent = journal_lines(service, 200, since_epoch=t_restart - 1)
        journal_errors = [
            line for line in recent
            if re.search(r"\[(ERROR|CRITICAL)\]|Traceback|Push rejected|rejected HTTP", line)
        ]
        saw_ml = any("Edge AI:" in line for line in recent)
        pushed = [line for line in recent if "Pushed TDS=" in line]
        print(f"  since restart: pushes={len(pushed)} edge_ai_logs={'yes' if saw_ml else 'no'} journal_errors={len(journal_errors)}")
        for line in journal_errors[:5]:
            print("    ! " + line)
        if not pushed:
            print("  WARNING: no 'Pushed TDS=' line since restart; check .env SENSOR_INGEST_KEY and network.")
        if not saw_ml:
            print("  WARNING: no 'Edge AI:' line since restart; the new sensor_client/ml_predict may not be active.")
    else:
        print("  service restart/verification skipped (systemd unit not installed here or --no-service).")
        print(f"  on the Pi run: sudo systemctl restart {service}")

    cloud_ok: bool | None = None
    if not args.no_cloud_check:
        env = sc.current_env()
        api_url = args.api_url or env.get("API_URL") or env.get("SENSOR_API_URL") or sc.DEFAULT_API_URL
        res = cloud_latest(api_url)
        print(f"  cloud latest ({api_url.rsplit('/ingest', 1)[0]}/latest):")
        if not res or "error" in res:
            print(f"    WARNING: cloud check failed: {(res or {}).get('error', 'no response')}")
        else:
            data = res.get("data") or {}
            ml = data.get("ml") or {}
            print(
                f"    fresh={res.get('fresh')} ageSec={res.get('ageSec')} tds={data.get('tds')} ph={data.get('ph')} "
                f"turbidity={data.get('turbidity')} calibration_version={data.get('calibration_version')}"
            )
            print(
                f"    ml: band={ml.get('band')} confidence={ml.get('ml_confidence')} p_potable={ml.get('ml_prob_potable')} "
                f"source={ml.get('ml_source')} safe={ml.get('safe')}"
            )
            cloud_ok = bool(res.get("fresh") and data.get("calibration_version", 0) >= CALIBRATION_VERSION and ml)
            if not cloud_ok:
                print("    WARNING: the cloud has not received a fresh calibration_version=2 + ML payload yet; see journal above.")

    passed = all(c["passed"] for c in proposal["checks"])
    service_problems = use_service and (
        service_ok is False or not service_active or not pushed or not saw_ml or bool(journal_errors) or bool(strays_after)
    )
    issues = bool(proposal["skipped"]) or not passed or service_problems or cloud_ok is False
    if issues:
        summary = "ATTENTION NEEDED — see warnings/FAIL lines above."
    elif use_service:
        summary = "OK — calibration v2 written, dynamic checks passed, service restarted cleanly."
    else:
        summary = (
            "OK — calibration v2 written and dynamic checks passed; service restart skipped here "
            f"(run 'sudo systemctl restart {service}' on the Pi)."
        )
    print("\nSummary: " + summary)
    for key, reason in proposal["skipped"].items():
        print(f"  skipped {key}: {reason} — fix the probe/wiring, then rerun this script")
    return 2 if issues else 0


if __name__ == "__main__":
    sys.exit(main())



