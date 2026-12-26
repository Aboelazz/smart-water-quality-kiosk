"""Tiny offline potability model for the Pi.

Uses the trained Logistic Regression weights from
ml_pipeline/models/logistic_regression.joblib, re-implemented with numpy
only so the Pi does not need pandas. If the model file or any dependency
is unavailable, inference silently falls back to the Decree 458/2007 rules
and the caller still gets a prediction.

Features must match training exactly:
    ph_compensated, tds_ppm_compensated, turbidity_ntu_filtered
Temperature compensation to 25 degC happens before the model (see
compensate_to_25c), same as in ml_pipeline script 01/03.
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")

logger = logging.getLogger("aqua-edge-ml")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "logistic_regression.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"

FEATURES = ["ph_compensated", "tds_ppm_compensated", "turbidity_ntu_filtered"]
REFERENCE_TEMP_C = 25.0
TDS_TEMP_COEFF = 0.02
PH_TEMP_COEFF = 0.003

_model: Any = None
_imputer_stats: np.ndarray | None = None
_scaler_mean: np.ndarray | None = None
_scaler_scale: np.ndarray | None = None
_coef: np.ndarray | None = None
_intercept: float | None = None
_classes: list[int] = [0, 1]
_loaded = False


def _load_model() -> bool:
    global _model, _scaler_mean, _scaler_scale, _coef, _intercept, _classes, _loaded
    if _loaded:
        return _model is not None or _coef is not None
    _loaded = True

    # Fast path: joblib pipeline, if the file and sklearn are available.
    try:
        import joblib

        if MODEL_PATH.exists():
            _model = joblib.load(MODEL_PATH)
            logger.info("ML model loaded (joblib pipeline): %s", MODEL_PATH.name)
            return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("joblib model unavailable (%s); trying numpy weights", exc)

    # Fallback path: plain numpy weights exported next to the model.
    try:
        weights_path = MODEL_PATH.with_name("logistic_weights.npz")
        if weights_path.exists():
            w = np.load(weights_path)
            _scaler_mean = np.asarray(w["scaler_mean"], dtype=float)
            _scaler_scale = np.asarray(w["scaler_scale"], dtype=float)
            _coef = np.asarray(w["coef"], dtype=float).reshape(-1)
            _intercept = float(np.asarray(w["intercept"]).reshape(-1)[0])
            _classes = [int(c) for c in np.asarray(w["classes"]).reshape(-1)]
            if "imputer_statistics" in w:
                global _imputer_stats
                _imputer_stats = np.asarray(w["imputer_statistics"], dtype=float)
            logger.info("ML model loaded (numpy weights): %s", weights_path.name)
            return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("numpy weights unavailable (%s)", exc)
    return False


def compensate_to_25c(ph: float, tds: float, temp_c: float) -> tuple[float, float]:
    """Same compensation as ml_pipeline script 01."""
    delta = temp_c - REFERENCE_TEMP_C
    return ph + PH_TEMP_COEFF * delta * (7.0 - ph), tds / (1.0 + TDS_TEMP_COEFF * delta)


def decree_band(ph_c: float, tds_c: float, turb: float) -> str:
    """Egyptian Decree 458/2007 band (mirrors ml_pipeline script 03)."""
    severe = ph_c < 6.0 or ph_c > 9.0 or tds_c > 1500 or turb > 5
    n_moderate = int(6.0 <= ph_c < 6.5 or 8.5 < ph_c <= 9.0) \
        + int(1000 < tds_c <= 1500) + int(1 < turb <= 5)
    if severe or n_moderate >= 2:
        return "unsafe"
    return "borderline" if n_moderate == 1 else "potable"


def _finite(x: float, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def predict_potability(ph: float, tds: float, turbidity: float, temp_c: float = 25.0) -> dict[str, Any]:
    """Run the offline model (if available) plus the Decree rule band.

    Input spikes have already been median-filtered by the caller; values
    are clamped to plausible sensor ranges before inference.
    """
    ph_c, tds_c = compensate_to_25c(_finite(ph, 7.0), _finite(tds, 0.0), _finite(temp_c, 25.0))
    turb_f = _finite(turbidity, 0.0)
    ph_c = min(14.0, max(0.0, ph_c))
    tds_c = min(10000.0, max(0.0, tds_c))
    turb_f = min(1000.0, max(0.0, turb_f))

    band = decree_band(ph_c, tds_c, turb_f)
    result: dict[str, Any] = {
        "band": band,
        "ph_compensated": round(ph_c, 2),
        "tds_ppm_compensated": round(tds_c, 1),
        "turbidity_filtered": round(turb_f, 2),
    }

    x = np.array([[ph_c, tds_c, turb_f]], dtype=float)
    prob_potable: float | None = None
    prediction: int | None = None
    source = "rules"

    if _load_model() and _model is not None:
        try:
            try:
                import pandas as pd

                x_named = pd.DataFrame(x, columns=FEATURES)
            except Exception:
                x_named = x
            prediction = int(_model.predict(x_named)[0])
            probs = _model.predict_proba(x_named)[0]
            classes = [int(c) for c in getattr(_model, "classes_", _classes)]
            prob_potable = float(probs[classes.index(1)]) if 1 in classes else float(probs[-1])
            source = "logistic_regression.joblib"
        except Exception as exc:  # noqa: BLE001
            logger.warning("joblib inference failed (%s); using rules", exc)
            prediction = None

    if prediction is None and _coef is not None and _scaler_mean is not None \
            and _scaler_scale is not None and _intercept is not None:
        try:
            row = x[0].astype(float).copy()
            if _imputer_stats is not None:
                bad = ~np.isfinite(row)
                if bad.any():
                    row[bad] = _imputer_stats[bad]
            z = ((row - _scaler_mean) / _scaler_scale) * _coef + _intercept
            # z is the logit for class 1 when classes are [0, 1]
            prob_potable = 1.0 / (1.0 + math.exp(-float(z[0]))) if z.size else None
            prediction = 1 if (prob_potable is not None and prob_potable >= 0.5) else 0
            source = "logistic_weights.npz"
        except Exception as exc:  # noqa: BLE001
            logger.warning("numpy inference failed (%s); using rules", exc)
            prediction = None

    if prediction is None:
        # Rules fallback: potable only when the band is clean.
        prediction = 1 if band == "potable" else 0
        prob_potable = 0.9 if band == "potable" else (0.5 if band == "borderline" else 0.1)
        source = "decree_rules"

    result["ml_potability"] = int(prediction)
    result["ml_prob_potable"] = round(float(prob_potable), 3) if prob_potable is not None else None
    result["ml_confidence"] = round(abs(float(prob_potable) - 0.5) * 2 * 100) if prob_potable is not None else None
    result["ml_source"] = source
    result["safe"] = bool(prediction == 1 and band == "potable")
    return result
