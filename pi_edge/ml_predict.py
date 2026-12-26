"""Tiny offline potability model for the Pi.

Uses the trained ~2 KB Logistic Regression pipeline shipped in
pi_edge/models/logistic_regression.joblib (copy of the same file in
ml_pipeline/models/), either directly through joblib/scikit-learn or
through exported NumPy weights (models/logistic_weights.npz) that
reproduce the same pipeline without pandas. If neither is available,
inference falls back to the Decree 458/2007 rules and the caller still
gets a prediction.

Features must match training exactly:
    ph_compensated, tds_ppm_compensated, turbidity_ntu_filtered
Temperature compensation to 25 degC happens before the model (see
compensate_to_25c), same as in ml_pipeline script 01/03.
"""

from __future__ import annotations

import logging
import math
import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")

logger = logging.getLogger("aqua-edge-ml")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "logistic_regression.joblib"
WEIGHTS_PATH = BASE_DIR / "models" / "logistic_weights.npz"
META_PATH = BASE_DIR / "models" / "model_metadata.json"

FEATURES = ["ph_compensated", "tds_ppm_compensated", "turbidity_ntu_filtered"]
REFERENCE_TEMP_C = 25.0
TDS_TEMP_COEFF = 0.02
PH_TEMP_COEFF = 0.003

# Training-set medians (same values stored in logistic_weights.npz), used
# only if a reading is missing and the weights file cannot be read.
FALLBACK_IMPUTER = (7.2807, 657.7598, 1.4510)

RULE_PROBABILITY = {
    "potable": 0.9,
    "borderline": 0.35,
    "unsafe": 0.05,
    "unknown": 0.05,
}

_model: Any = None
_imputer_stats: np.ndarray | None = None
_scaler_mean: np.ndarray | None = None
_scaler_scale: np.ndarray | None = None
_coef: np.ndarray | None = None
_intercept: float | None = None
_classes: list[int] = [0, 1]
_loaded = False


def _load_imputer_from_model(model: Any) -> np.ndarray | None:
    try:
        steps = getattr(model, "named_steps", {}) or {}
        imputer = steps.get("imputer")
        stats = getattr(imputer, "statistics_", None)
        if stats is not None:
            arr = np.asarray(stats, dtype=float).reshape(-1)
            if arr.shape == (3,):
                return arr
    except Exception:  # noqa: BLE001 - optional metadata only
        pass
    return None


def _load_numpy_weights() -> bool:
    """Load exported pipeline weights (imputer, scaler, logistic coef)."""
    global _imputer_stats, _scaler_mean, _scaler_scale, _coef, _intercept, _classes
    if _coef is not None and _scaler_mean is not None and _scaler_scale is not None:
        return True
    try:
        if not WEIGHTS_PATH.exists():
            return False
        with np.load(WEIGHTS_PATH) as w:
            mean = np.asarray(w["scaler_mean"], dtype=float).reshape(-1)
            scale = np.asarray(w["scaler_scale"], dtype=float).reshape(-1)
            coef = np.asarray(w["coef"], dtype=float).reshape(-1)
            intercept = float(np.asarray(w["intercept"]).reshape(-1)[0])
            classes = [int(c) for c in np.asarray(w["classes"]).reshape(-1)]
            imputer = np.asarray(w["imputer_statistics"], dtype=float).reshape(-1) \
                if "imputer_statistics" in w else None
        if mean.shape != (3,) or scale.shape != (3,) or coef.shape != (3,):
            raise ValueError("unexpected weight shapes")
        if np.any(scale == 0):
            raise ValueError("zero scaler scale")
        _scaler_mean, _scaler_scale, _coef = mean, scale, coef
        _intercept, _classes = intercept, classes
        if imputer is not None and imputer.shape == (3,):
            _imputer_stats = imputer
        logger.info("ML model loaded (numpy weights): %s", WEIGHTS_PATH.name)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("numpy weights unavailable (%s)", exc)
        return False


def _load_model() -> bool:
    global _model, _imputer_stats, _loaded
    if _loaded:
        return _model is not None or _coef is not None
    _loaded = True

    force_numpy = os.environ.get("AQUA_ML_FORCE_NUMPY", "").strip().lower() in {"1", "true", "yes"}
    if not force_numpy:
        # Fast path: the original joblib pipeline, if the file and sklearn exist.
        try:
            import joblib

            if MODEL_PATH.exists():
                _model = joblib.load(MODEL_PATH)
                stats = _load_imputer_from_model(_model)
                if stats is not None:
                    _imputer_stats = stats
                logger.info("ML model loaded (joblib pipeline): %s", MODEL_PATH.name)
                return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("joblib model unavailable (%s); trying numpy weights", exc)

    # Fallback path: plain numpy weights exported next to the model.
    return _load_numpy_weights()


def _imputer_values() -> np.ndarray:
    if _imputer_stats is not None and _imputer_stats.shape == (3,):
        return _imputer_stats
    return np.asarray(FALLBACK_IMPUTER, dtype=float)


def compensate_to_25c(
    ph: float,
    tds: float,
    temp_c: float,
    *,
    tds_already_compensated: bool = False,
) -> tuple[float, float]:
    """Same compensation as ml_pipeline script 01.

    The Pi's voltage-to-ppm conversion already corrects TDS to 25 degC, so
    sensor_client.py sets tds_already_compensated=True to avoid correcting
    TDS twice. pH is still corrected here because the voltage conversion
    has no pH temperature correction.
    """
    delta = temp_c - REFERENCE_TEMP_C
    ph_c = ph + PH_TEMP_COEFF * delta * (7.0 - ph)
    tds_c = tds if tds_already_compensated else tds / (1.0 + TDS_TEMP_COEFF * delta)
    return ph_c, tds_c


def decree_band(ph_c: float, tds_c: float, turb: float) -> str:
    """Egyptian Decree 458/2007 band (mirrors ml_pipeline script 03)."""
    severe = ph_c < 6.0 or ph_c > 9.0 or tds_c > 1500 or turb > 5
    n_moderate = int(6.0 <= ph_c < 6.5 or 8.5 < ph_c <= 9.0) \
        + int(1000 < tds_c <= 1500) + int(1 < turb <= 5)
    if severe or n_moderate >= 2:
        return "unsafe"
    return "borderline" if n_moderate == 1 else "potable"


def _number(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _clamp(value: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, value))


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1.0 + exp)


def _predict_sklearn(x: np.ndarray) -> tuple[int, float]:
    try:
        import pandas as pd

        model_input: Any = pd.DataFrame(x, columns=FEATURES)
    except Exception:  # noqa: BLE001 - pandas is optional on the Pi
        model_input = x
    prediction = int(_model.predict(model_input)[0])
    probs = np.asarray(_model.predict_proba(model_input)[0], dtype=float)
    classes = [int(c) for c in getattr(_model, "classes_", _classes)]
    pos_index = classes.index(1) if 1 in classes else len(classes) - 1
    return prediction, float(probs[pos_index])


def _predict_numpy(x: np.ndarray) -> tuple[int, float]:
    row = x[0].astype(float)
    scaled = (row - _scaler_mean) / _scaler_scale
    logit = float(np.dot(scaled, _coef)) + float(_intercept)
    prob_last = _sigmoid(logit)
    # Binary sklearn LogisticRegression fits coef for the last class in classes_.
    pos_index = _classes.index(1) if 1 in _classes else len(_classes) - 1
    prob_potable = prob_last if pos_index == len(_classes) - 1 else 1.0 - prob_last
    return (1 if prob_potable >= 0.5 else 0), prob_potable


def predict_potability(
    ph: float,
    tds: float,
    turbidity: float,
    temp_c: float = 25.0,
    *,
    tds_already_compensated: bool = False,
) -> dict[str, Any]:
    """Run the offline model (if available) plus the Decree rule band.

    Sensor spikes are median-filtered by the caller; inputs are clamped to
    plausible sensor ranges here. Non-finite readings are replaced with the
    training medians for the model, but the Decree band becomes "unknown"
    and `safe` is False so a failed probe can never produce a safe verdict.

    Returns keys: band, ph_compensated, tds_ppm_compensated,
    turbidity_filtered, ml_potability, ml_prob_potable, ml_confidence,
    ml_source, safe.
    """
    ph_raw = _number(ph)
    tds_raw = _number(tds)
    turb_raw = _number(turbidity)
    temp_raw = _number(temp_c)
    readings_complete = None not in (ph_raw, tds_raw, turb_raw)
    temp = 25.0 if temp_raw is None else _clamp(temp_raw, -10.0, 60.0)

    model_ready = _load_model()
    imputed = _imputer_values()
    ph_in = _clamp(ph_raw, 0.0, 14.0) if ph_raw is not None else float(imputed[0])
    tds_in = _clamp(tds_raw, 0.0, 10000.0) if tds_raw is not None else float(imputed[1])
    turb_in = _clamp(turb_raw, 0.0, 1000.0) if turb_raw is not None else float(imputed[2])

    ph_c, tds_c = compensate_to_25c(
        ph_in, tds_in, temp, tds_already_compensated=tds_already_compensated
    )
    ph_c = _clamp(ph_c, 0.0, 14.0)
    tds_c = _clamp(tds_c, 0.0, 10000.0)
    turb_f = turb_in

    band = decree_band(ph_c, tds_c, turb_f) if readings_complete else "unknown"
    result: dict[str, Any] = {
        "band": band,
        "ph_compensated": round(ph_c, 2),
        "tds_ppm_compensated": round(tds_c, 1),
        "turbidity_filtered": round(turb_f, 2),
    }

    x = np.array([[ph_c, tds_c, turb_f]], dtype=float)
    prob_potable: float | None = None
    prediction: int | None = None
    source = "decree_rules"

    if model_ready and _model is not None:
        try:
            prediction, prob_potable = _predict_sklearn(x)
            source = "logistic_regression.joblib"
        except Exception as exc:  # noqa: BLE001 - version mismatch etc.
            logger.warning("joblib inference failed (%s); trying numpy weights", exc)
            prediction = None
            _load_numpy_weights()

    if prediction is None and _coef is not None and _scaler_mean is not None \
            and _scaler_scale is not None and _intercept is not None:
        try:
            prediction, prob_potable = _predict_numpy(x)
            source = "logistic_weights.npz"
        except Exception as exc:  # noqa: BLE001
            logger.warning("numpy inference failed (%s); using rules", exc)
            prediction = None
            prob_potable = None

    if prediction is None:
        # Rules fallback: potable only when the Decree band is clean.
        prob_potable = RULE_PROBABILITY.get(band, RULE_PROBABILITY["unknown"])
        prediction = 1 if prob_potable >= 0.5 else 0
        source = "decree_rules"

    prob_potable = _clamp(float(prob_potable), 0.0, 1.0)
    result["ml_potability"] = int(prediction)
    result["ml_prob_potable"] = round(prob_potable, 3)
    result["ml_confidence"] = int(round(abs(prob_potable - 0.5) * 2.0 * 100.0))
    result["ml_source"] = source
    result["safe"] = bool(readings_complete and prediction == 1 and band == "potable")
    return result
