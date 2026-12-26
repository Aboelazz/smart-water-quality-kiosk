"""Offline tests for the Pi Edge AI module (stdlib unittest, no pytest needed).

Run from the repository root:
    python -m unittest discover -s pi_edge -p "test_*.py" -v
"""

from __future__ import annotations

import json
import sys
import unittest
import warnings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import ml_predict  # noqa: E402
import sensor_client  # noqa: E402


def reset_state() -> None:
    ml_predict._model = None
    ml_predict._imputer_stats = None
    ml_predict._scaler_mean = None
    ml_predict._scaler_scale = None
    ml_predict._coef = None
    ml_predict._intercept = None
    ml_predict._classes = [0, 1]
    ml_predict._loaded = False


class MlpredictTests(unittest.TestCase):
    def setUp(self) -> None:
        # unittest resets warning filters per test; keep output clean like production.
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
        reset_state()

    def tearDown(self) -> None:
        reset_state()

    def test_mineral_water_reference(self) -> None:
        result = ml_predict.predict_potability(7.3, 127.0, 0.5, 25.0)
        self.assertEqual(result["ml_potability"], 1)
        self.assertEqual(result["band"], "potable")
        self.assertTrue(result["safe"])
        self.assertAlmostEqual(result["ml_prob_potable"], 0.891, delta=0.002)
        self.assertEqual(result["ml_confidence"], 78)
        self.assertIn(result["ml_source"], {"logistic_regression.joblib", "logistic_weights.npz"})

    def test_high_tds_is_not_potable(self) -> None:
        result = ml_predict.predict_potability(7.0, 1270.0, 0.4, 25.0)
        self.assertEqual(result["band"], "borderline")
        self.assertEqual(result["ml_potability"], 0)
        self.assertFalse(result["safe"])
        self.assertAlmostEqual(result["ml_prob_potable"], 0.369, delta=0.002)

    def test_high_turbidity_unsafe(self) -> None:
        result = ml_predict.predict_potability(7.2, 200.0, 8.0, 25.0)
        self.assertEqual(result["band"], "unsafe")
        self.assertEqual(result["ml_potability"], 0)
        self.assertFalse(result["safe"])

    def test_high_ph_borderline_not_safe(self) -> None:
        result = ml_predict.predict_potability(8.9, 127.0, 0.5, 25.0)
        self.assertEqual(result["band"], "borderline")
        self.assertEqual(result["ml_potability"], 1)
        self.assertFalse(result["safe"])

    def test_low_ph_band_is_unsafe_even_if_model_says_potable(self) -> None:
        result = ml_predict.predict_potability(5.4, 200.0, 0.5, 25.0)
        self.assertEqual(result["band"], "unsafe")
        self.assertFalse(result["safe"])

    def test_decree_band_boundaries(self) -> None:
        self.assertEqual(ml_predict.decree_band(7.0, 127.0, 1.0), "potable")
        self.assertEqual(ml_predict.decree_band(7.0, 1000.0, 0.5), "potable")
        self.assertEqual(ml_predict.decree_band(6.3, 127.0, 0.5), "borderline")
        self.assertEqual(ml_predict.decree_band(7.0, 1100.0, 2.0), "unsafe")
        self.assertEqual(ml_predict.decree_band(9.1, 127.0, 0.5), "unsafe")
        self.assertEqual(ml_predict.decree_band(7.0, 1600.0, 0.5), "unsafe")
        self.assertEqual(ml_predict.decree_band(7.0, 127.0, 5.5), "unsafe")

    def test_nan_and_missing_readings_never_safe(self) -> None:
        for args in ((float("nan"), 127.0, 0.5, 25.0),
                     (7.3, None, 0.5, 25.0),
                     (7.3, 127.0, float("inf"), 25.0)):
            result = ml_predict.predict_potability(*args)
            self.assertEqual(result["band"], "unknown")
            self.assertFalse(result["safe"])
            self.assertIn(result["ml_potability"], (0, 1))
            self.assertGreaterEqual(result["ml_prob_potable"], 0.0)
            self.assertLessEqual(result["ml_prob_potable"], 1.0)

    def test_temperature_compensation_and_tds_flag(self) -> None:
        ph_c, tds_c = ml_predict.compensate_to_25c(7.4, 300.0, 35.0)
        self.assertAlmostEqual(ph_c, 7.388, places=6)
        self.assertAlmostEqual(tds_c, 250.0, places=6)
        _, tds_flag = ml_predict.compensate_to_25c(7.4, 300.0, 35.0, tds_already_compensated=True)
        self.assertAlmostEqual(tds_flag, 300.0, places=6)

        result = ml_predict.predict_potability(7.3, 127.0, 0.2, 35.0, tds_already_compensated=True)
        self.assertAlmostEqual(result["tds_ppm_compensated"], 127.0, places=1)
        self.assertAlmostEqual(result["ph_compensated"], 7.29, places=2)
        double = ml_predict.predict_potability(7.3, 127.0, 0.2, 35.0)
        self.assertAlmostEqual(double["tds_ppm_compensated"], 105.8, places=1)

    def test_missing_model_falls_back_to_decree_rules(self) -> None:
        old_model, old_weights = ml_predict.MODEL_PATH, ml_predict.WEIGHTS_PATH
        try:
            ml_predict.MODEL_PATH = BASE_DIR / "models" / "__missing__.joblib"
            ml_predict.WEIGHTS_PATH = BASE_DIR / "models" / "__missing__.npz"
            reset_state()
            result = ml_predict.predict_potability(7.3, 127.0, 0.5, 25.0)
            self.assertEqual(result["ml_source"], "decree_rules")
            self.assertEqual(result["ml_potability"], 1)
            self.assertAlmostEqual(result["ml_prob_potable"], 0.9, places=3)
            self.assertEqual(result["ml_confidence"], 80)
            self.assertTrue(result["safe"])

            reset_state()
            borderline = ml_predict.predict_potability(7.0, 1270.0, 0.4, 25.0)
            self.assertEqual(borderline["ml_source"], "decree_rules")
            self.assertEqual(borderline["ml_potability"], 0)
            self.assertFalse(borderline["safe"])
        finally:
            ml_predict.MODEL_PATH, ml_predict.WEIGHTS_PATH = old_model, old_weights
            reset_state()

    def test_numpy_weights_match_joblib_pipeline(self) -> None:
        try:
            import joblib
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"joblib unavailable: {exc}")
        if not ml_predict.MODEL_PATH.exists():
            self.skipTest("joblib model missing")

        cases = [
            (7.3, 127.0, 0.5, 25.0),
            (7.0, 1270.0, 0.4, 25.0),
            (7.2, 200.0, 8.0, 25.0),
            (8.9, 127.0, 0.5, 25.0),
            (5.4, 200.0, 0.5, 25.0),
            (7.4, 300.0, 0.6, 35.0),
            (float("nan"), 127.0, 0.5, 25.0),
            (9.5, 2000.0, 6.0, 15.0),
        ]

        # Path 1: original joblib pipeline (sklearn)
        try:
            reset_state()
            ml_predict._model = joblib.load(ml_predict.MODEL_PATH)
            stats = ml_predict._load_imputer_from_model(ml_predict._model)
            if stats is not None:
                ml_predict._imputer_stats = stats
            ml_predict._loaded = True
            joblib_results = [ml_predict.predict_potability(*args) for args in cases]
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"scikit-learn/pandas unavailable: {exc}")

        # Path 2: exported NumPy weights
        reset_state()
        self.assertTrue(ml_predict._load_numpy_weights())
        ml_predict._loaded = True
        numpy_results = [ml_predict.predict_potability(*args) for args in cases]

        for joblib_result, numpy_result in zip(joblib_results, numpy_results):
            self.assertEqual(joblib_result["ml_source"], "logistic_regression.joblib")
            self.assertEqual(numpy_result["ml_source"], "logistic_weights.npz")
            self.assertEqual(joblib_result["ml_potability"], numpy_result["ml_potability"])
            self.assertEqual(joblib_result["band"], numpy_result["band"])
            self.assertEqual(joblib_result["safe"], numpy_result["safe"])
            self.assertAlmostEqual(joblib_result["ml_prob_potable"], numpy_result["ml_prob_potable"], delta=0.001)
            self.assertLessEqual(abs(joblib_result["ml_confidence"] - numpy_result["ml_confidence"]), 1)


class SensorClientCalibrationTests(unittest.TestCase):
    def test_repo_calibration_is_v2(self) -> None:
        cal = json.loads((BASE_DIR / "calibration.json").read_text(encoding="utf-8"))
        self.assertIs(cal["calibrated"], True)
        self.assertEqual(cal["calibration_version"], 2)
        self.assertAlmostEqual(cal["tds_k_value"], 3.2152)
        self.assertAlmostEqual(cal["ph_neutral_voltage"], 1.978)
        self.assertAlmostEqual(cal["turbidity_clear_voltage"], 1.624)
        self.assertIs(sensor_client.DEFAULT_CALIBRATION["calibrated"], True)
        self.assertEqual(sensor_client.DEFAULT_CALIBRATION["calibration_version"], 2)

    def test_simulated_reference_voltages_roundtrip(self) -> None:
        for calibrate in (
            sensor_client.DEFAULT_CALIBRATION,
            {
                "a0_tds_multiplier": 1.0,
                "a1_ph_multiplier": 2.0,
                "a2_turbidity_multiplier": 2.0,
                "tds_k_value": 1.0,
                "ph_neutral_voltage": 2.5,
                "ph_slope": -5.7,
                "turbidity_clear_voltage": 4.1,
                "turbidity_slope": -1120.4,
            },
        ):
            volts = sensor_client.read_median_voltages(None, calibrate, 25.0)
            tds, ph, turbidity = sensor_client.convert_readings(*volts, calibrate, 25.0)
            self.assertAlmostEqual(tds, 127.0, delta=0.2)
            self.assertAlmostEqual(ph, 7.3, delta=0.01)
            self.assertAlmostEqual(turbidity, 0.2, delta=0.05)

        volts = sensor_client.read_median_voltages(None, sensor_client.DEFAULT_CALIBRATION, 35.0)
        tds, ph, turbidity = sensor_client.convert_readings(*volts, sensor_client.DEFAULT_CALIBRATION, 35.0)
        self.assertAlmostEqual(tds, 127.0, delta=0.2)
        self.assertAlmostEqual(ph, 7.3, delta=0.01)
        result = ml_predict.predict_potability(ph, tds, turbidity, 35.0, tds_already_compensated=True)
        self.assertEqual(result["band"], "potable")
        self.assertAlmostEqual(result["tds_ppm_compensated"], 127.0, delta=0.2)
        self.assertTrue(result["safe"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
