"""Tests for diagnose_calibrate.py (no ADC, no systemd, no network needed)."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import diagnose_calibrate as dc
import sensor_client as sc

OFFSETS = [
    0.0002, -0.0001, 0.0000, 0.0003, -0.0002, 0.0001, -0.0003, 0.0002,
    0.0000, -0.0001, 0.0003, -0.0002, 0.0001, -0.0001, 0.0000,
]
OLD_CAL = {
    "calibrated": False,
    "notes": "old defaults",
    "a0_tds_multiplier": 1.0,
    "a1_ph_multiplier": 2.0,
    "a2_turbidity_multiplier": 2.0,
    "tds_k_value": 1.0,
    "ph_neutral_voltage": 2.5,
    "ph_slope": -5.7,
    "turbidity_clear_voltage": 4.1,
    "turbidity_slope": -1120.4,
}


def noisy(center: float) -> list[float]:
    return [round(center + off, 5) for off in OFFSETS]


def mineral_raw(tds: float = 0.4613, ph: float = 0.1321, turb: float = 0.2814) -> dict[str, list[float]]:
    return {"tds": noisy(tds), "ph": noisy(ph), "turbidity": noisy(turb)}


class DiagnoseCalibrateTests(unittest.TestCase):
    def test_responsive_mineral_water_solves_v2(self):
        channels, healths = dc.analyze_channels(mineral_raw(), OLD_CAL)
        for key in dc.CHANNEL_NAMES:
            self.assertEqual(healths[key].status, "ok", key)
            self.assertFalse(healths[key].blocking, key)

        proposal = dc.build_proposal(OLD_CAL, channels, healths, temp_c=25.0)
        self.assertTrue(proposal["ok"])
        self.assertEqual(proposal["skipped"], {})
        self.assertEqual(proposal["new_calibration"]["calibration_version"], 2)
        self.assertTrue(proposal["new_calibration"]["calibrated"])

        # Exact solved constants (not hardcoded): tds_k = target / (cubic(v) * 0.5)
        base = (133.42 * 0.4613**3 - 255.86 * 0.4613**2 + 857.39 * 0.4613) * 0.5
        self.assertAlmostEqual(proposal["new_calibration"]["tds_k_value"], 127.0 / base, places=4)
        # neutral = v_ph - (target - 7) * 3.5 / slope
        self.assertAlmostEqual(
            proposal["new_calibration"]["ph_neutral_voltage"], 0.2642 + 0.3 * 3.5 / 5.7, places=4
        )
        self.assertAlmostEqual(proposal["new_calibration"]["turbidity_clear_voltage"], 0.5628, places=4)

        # Predicted readings match the mineral-water reference.
        pred = proposal["predicted"]
        self.assertAlmostEqual(pred[0], 127.0, delta=0.15)
        self.assertAlmostEqual(pred[1], 7.3, delta=0.011)
        self.assertLessEqual(pred[2], 0.5)
        self.assertTrue(all(c["passed"] for c in proposal["checks"]))

        # End-to-end with sensor_client.convert_readings: targets + dynamic response.
        new_cal = proposal["new_calibration"]
        v_tds, v_ph, v_turb = 0.4613, 0.2642, 0.5628
        tds, ph, turb = sc.convert_readings(v_tds, v_ph, v_turb, new_cal, 25.0)
        self.assertAlmostEqual(tds, 127.0, delta=0.11)
        self.assertAlmostEqual(ph, 7.3, delta=0.011)
        self.assertLessEqual(turb, 0.5)

        up = sc.convert_readings(v_tds + 0.05, v_ph + 0.1, v_turb - 0.1, new_cal, 25.0)
        down = sc.convert_readings(v_tds - 0.05, v_ph - 0.1, v_turb + 0.1, new_cal, 25.0)
        self.assertGreater(up[0], tds)
        self.assertLess(down[0], tds)
        self.assertLess(up[1], ph)
        self.assertGreater(down[1], ph)
        self.assertGreater(up[2], turb)
        self.assertLessEqual(down[2], 0.21)
        # Physical clamps hold even for extreme voltages.
        self.assertEqual(sc.convert_readings(v_tds, v_ph + 50.0, v_turb, new_cal, 25.0)[1], 0.0)
        self.assertEqual(sc.convert_readings(v_tds, v_ph - 50.0, v_turb, new_cal, 25.0)[1], 14.0)

    def test_flatlined_ph_is_flagged_and_not_calibrated(self):
        raw = mineral_raw()
        raw["ph"] = [0.2642] * 15
        channels, healths = dc.analyze_channels(raw, OLD_CAL)
        self.assertEqual(healths["ph"].status, "flatline")
        self.assertTrue(healths["ph"].blocking)
        self.assertTrue(any("stuck or dried out" in w for w in healths["ph"].warnings))

        proposal = dc.build_proposal(OLD_CAL, channels, healths, temp_c=25.0)
        self.assertIn("ph", proposal["skipped"])
        self.assertNotIn("ph_neutral_voltage", proposal["updates"])
        self.assertEqual(proposal["new_calibration"]["ph_neutral_voltage"], 2.5)
        self.assertFalse(proposal["ok"])
        # Healthy channels still get calibrated; pH is not faked to 7.3.
        self.assertIn("tds_k_value", proposal["updates"])
        self.assertIn("turbidity_clear_voltage", proposal["updates"])
        self.assertAlmostEqual(proposal["predicted"][0], 127.0, delta=0.15)
        self.assertNotAlmostEqual(proposal["predicted"][1], 7.3, places=2)
        self.assertFalse(proposal["new_calibration"]["last_calibration"]["applied"]["ph"])
        self.assertTrue(all(c["passed"] for c in proposal["checks"]))

    def test_rail_saturated_ph_is_blocked(self):
        raw = mineral_raw()
        raw["ph"] = [0.0018, 0.0020, 0.0019, 0.0021, 0.0020, 0.0020, 0.0019, 0.0020,
                     0.0021, 0.0020, 0.0019, 0.0020, 0.0021, 0.0020, 0.0020]
        channels, healths = dc.analyze_channels(raw, OLD_CAL)
        self.assertEqual(healths["ph"].status, "rail_low")
        self.assertTrue(healths["ph"].blocking)
        self.assertTrue(any("ground rail" in w for w in healths["ph"].warnings))
        self.assertTrue(any("stuck or dried out" in w for w in healths["ph"].warnings))
        proposal = dc.build_proposal(OLD_CAL, channels, healths, temp_c=25.0)
        self.assertIn("ph", proposal["skipped"])
        self.assertEqual(proposal["new_calibration"]["ph_neutral_voltage"], 2.5)

    def test_tds_rail_low_blocks_tds_only(self):
        raw = mineral_raw(tds=0.002)
        channels, healths = dc.analyze_channels(raw, OLD_CAL)
        self.assertEqual(healths["tds"].status, "rail_low")
        proposal = dc.build_proposal(OLD_CAL, channels, healths, temp_c=25.0)
        self.assertIn("tds", proposal["skipped"])
        self.assertEqual(proposal["new_calibration"]["tds_k_value"], 1.0)
        self.assertIn("ph_neutral_voltage", proposal["updates"])
        self.assertIn("turbidity_clear_voltage", proposal["updates"])

    def test_temperature_compensated_tds_slope(self):
        raw = mineral_raw(tds=0.412)
        channels, healths = dc.analyze_channels(raw, OLD_CAL)
        proposal = dc.build_proposal(OLD_CAL, channels, healths, temp_c=31.0)
        self.assertEqual(proposal["new_calibration"]["last_calibration"]["temperature_c"], 31.0)
        v_tds = channels["tds"].conditioned_median
        v_ph = channels["ph"].conditioned_median
        v_turb = channels["turbidity"].conditioned_median
        tds31, _, _ = sc.convert_readings(v_tds, v_ph, v_turb, proposal["new_calibration"], 31.0)
        self.assertAlmostEqual(tds31, 127.0, delta=0.15)
        tds25, _, _ = sc.convert_readings(v_tds, v_ph, v_turb, proposal["new_calibration"], 25.0)
        self.assertNotAlmostEqual(tds25, tds31, places=1)
        hi = sc.convert_readings(v_tds + 0.05, v_ph, v_turb, proposal["new_calibration"], 31.0)[0]
        lo = sc.convert_readings(v_tds - 0.05, v_ph, v_turb, proposal["new_calibration"], 31.0)[0]
        self.assertLess(lo, tds31)
        self.assertGreater(hi, tds31)

    def test_low_noise_warns_but_does_not_block(self):
        raw = mineral_raw()
        raw["ph"] = [0.1321] * 14 + [0.1333]  # p2p 1.2 mV
        channels, healths = dc.analyze_channels(raw, OLD_CAL)
        self.assertEqual(healths["ph"].status, "ok")
        self.assertFalse(healths["ph"].blocking)
        self.assertTrue(any("very low" in w for w in healths["ph"].warnings))

    def test_invalid_samples_rejected(self):
        calib = dict(OLD_CAL)
        with self.assertRaises(ValueError):
            dc.summarize_channel("tds", [], calib)
        with self.assertRaises(ValueError):
            dc.summarize_channel("ph", [0.1, float("nan")], calib)

    def test_write_calibration_backup_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "calibration.json"
            path.write_text(json.dumps(OLD_CAL, indent=2) + "\n", encoding="utf-8")
            channels, healths = dc.analyze_channels(mineral_raw(), OLD_CAL)
            proposal = dc.build_proposal(OLD_CAL, channels, healths, temp_c=25.0)
            backup1 = dc.write_calibration(path, proposal["new_calibration"])
            self.assertIsNotNone(backup1)
            self.assertEqual(json.loads(backup1.read_text(encoding="utf-8")), OLD_CAL)
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["calibration_version"], 2)
            self.assertTrue(loaded["calibrated"])
            self.assertEqual(loaded["a0_tds_multiplier"], 1.0)
            self.assertEqual(loaded["last_calibration"]["temperature_c"], 25.0)

            second = dict(proposal["new_calibration"], tds_k_value=0.5)
            backup2 = dc.write_calibration(path, second)
            self.assertIsNotNone(backup2)
            self.assertNotEqual(backup1, backup2)
            self.assertEqual(json.loads(backup2.read_text(encoding="utf-8"))["tds_k_value"],
                             loaded["tds_k_value"])
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["tds_k_value"], 0.5)
            merged = sc.load_json(path, sc.DEFAULT_CALIBRATION)
            self.assertEqual(merged["calibration_version"], 2)
            self.assertEqual(merged["tds_k_value"], 0.5)

    def test_sensor_client_supports_v2(self):
        with tempfile.TemporaryDirectory() as td:
            old = Path(td) / "old_client.py"
            old.write_text("from ml_predict import predict_potability\npayload = {'ml': None}\n", encoding="utf-8")
            new = Path(td) / "new_client.py"
            new.write_text("from ml_predict import predict_potability\npayload = {'calibration_version': 2}\n", encoding="utf-8")
            self.assertFalse(dc.sensor_client_supports_v2(old))
            self.assertTrue(dc.sensor_client_supports_v2(new))
            self.assertFalse(dc.sensor_client_supports_v2(Path(td) / "missing.py"))

    def _run_cli(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = dc.main(argv)
        return rc, buf.getvalue()

    def test_cli_read_only_apply_and_blocked_ph(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            calib = tdp / "calibration.json"
            calib.write_text(json.dumps(OLD_CAL, indent=2) + "\n", encoding="utf-8")
            config = tdp / "config.json"
            config.write_text(json.dumps({"default_temp_c": 25.0}), encoding="utf-8")
            fixture = tdp / "raw.json"
            fixture.write_text(json.dumps({"raw": mineral_raw()}), encoding="utf-8")
            common = ["--fixture", str(fixture), "--calibration", str(calib), "--config", str(config),
                      "--no-service", "--no-cloud-check", "--wait", "0"]

            rc, out = self._run_cli(common)
            self.assertEqual(rc, 0, out)
            self.assertIn("median=", out)
            self.assertIn("A0 TDS (V)", out)
            self.assertIn("[PASS] TDS target", out)
            self.assertIn("NOT modified", out)
            self.assertEqual(json.loads(calib.read_text(encoding="utf-8"))["tds_k_value"], 1.0)
            self.assertEqual(list(tdp.glob("calibration.json.bak-*")), [])

            rc, out = self._run_cli(["--apply", *common])
            self.assertEqual(rc, 0, out)
            self.assertIn("wrote", out)
            self.assertIn("calibration_version=2", out)
            saved = json.loads(calib.read_text(encoding="utf-8"))
            self.assertEqual(saved["calibration_version"], 2)
            self.assertTrue(saved["calibrated"])
            self.assertAlmostEqual(saved["tds_k_value"], 0.717181, places=4)
            self.assertEqual(len(list(tdp.glob("calibration.json.bak-*"))), 1)

            # Flatlined pH -> pH skipped, TDS/turbidity applied, exit code 2, not faked.
            bad = mineral_raw()
            bad["ph"] = [0.2] * 15
            bad_fixture = tdp / "raw_bad.json"
            bad_fixture.write_text(json.dumps({"raw": bad}), encoding="utf-8")
            calib2 = tdp / "calibration2.json"
            calib2.write_text(json.dumps(OLD_CAL, indent=2) + "\n", encoding="utf-8")
            rc, out = self._run_cli([
                "--apply", "--fixture", str(bad_fixture), "--calibration", str(calib2),
                "--config", str(config), "--no-service", "--no-cloud-check", "--wait", "0",
            ])
            self.assertEqual(rc, 2, out)
            self.assertIn("ph SKIPPED (channel flatline)", out)
            self.assertIn("dried out", out)
            saved2 = json.loads(calib2.read_text(encoding="utf-8"))
            self.assertEqual(saved2["ph_neutral_voltage"], 2.5)
            self.assertEqual(saved2["calibration_version"], 2)
            self.assertIn("tds_k_value", saved2)
            self.assertNotEqual(saved2["tds_k_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
