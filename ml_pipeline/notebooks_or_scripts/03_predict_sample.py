#!/usr/bin/env python3
"""
Predict potability for one new water sample.

Give the sensor readings (pH, TDS, turbidity, temperature). The readings
get the same temperature correction as in training. If you pass repeated
readings with --ph-list, --tds-list or --turbidity-list, the median of
each list is used. That removes single spikes the way the median filter
does on the kiosk stream.

The model is read from models/model_metadata.json unless --model is
given. The output also includes the Decree 458/2007 check for each
sensor, a filtration suggestion, and the three closest training samples.

Examples:
    python 03_predict_sample.py --ph 7.4 --tds 320 --turbidity 0.6 --temp 25
    python 03_predict_sample.py --ph-list 7.3,7.4,11.2,7.5,7.4 --tds-list 310,325,980,318,322 --turbidity-list 0.5,0.7,4.9,0.6,0.6 --temp 27
    python 03_predict_sample.py

Exit code 0 means a prediction was made. Exit code 2 means the input was
invalid. The prediction only covers pH, TDS and turbidity. It says
nothing about microbial safety.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"

# Keep in sync with 01/02 (also stored in models/model_metadata.json)
FEATURES = ["ph_compensated", "tds_ppm_compensated", "turbidity_ntu_filtered"]
REFERENCE_TEMP_C = 25.0
TDS_TEMP_COEFF = 0.02
PH_TEMP_COEFF = 0.003
MODEL_FILES = {
    "Random Forest": "random_forest.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Logistic Regression": "logistic_regression.joblib",
}


def compensate(ph: float, tds: float, temp: float) -> tuple[float, float]:
    delta = temp - REFERENCE_TEMP_C
    return ph + PH_TEMP_COEFF * delta * (7.0 - ph), tds / (1 + TDS_TEMP_COEFF * delta)


def rule_band(ph_c: float, tds_c: float, turb: float) -> str:
    severe = ph_c < 6.0 or ph_c > 9.0 or tds_c > 1500 or turb > 5
    n_moderate = int(6.0 <= ph_c < 6.5 or 8.5 < ph_c <= 9.0) \
        + int(1000 < tds_c <= 1500) + int(1 < turb <= 5)
    if severe or n_moderate >= 2:
        return "unsafe"
    return "borderline" if n_moderate == 1 else "potable"


def filtration_recommendation(ph_c: float, tds_c: float, turb: float, band: str) -> str:
    if band == "potable":
        return ("No treatment required on the measured chemical/physical parameters; "
                "verify microbiologically before drinking.")
    reasons = []
    if turb > 5:
        reasons.append("multi-stage treatment (sediment pre-filter + activated carbon + "
                       "RO/UV disinfection); do not drink untreated")
    elif turb > 1:
        reasons.append("sediment pre-filter + activated-carbon filtration, then retest turbidity")
    if tds_c > 1500:
        reasons.append("reverse osmosis / demineralisation required for high TDS")
    elif tds_c > 1000:
        reasons.append("reverse osmosis advised to bring TDS within the 1000 mg/L Egyptian limit")
    if ph_c < 6.0 or ph_c > 9.0:
        reasons.append("pH correction (remineralisation / dosing) required before use")
    elif not (6.5 <= ph_c <= 8.5):
        reasons.append("pH adjustment advised (outside the 6.5-8.5 range)")
    return "; ".join(reasons) if reasons else "Monitor and retest; consider carbon filtration."


def _parse_list(text: str | None) -> list[float] | None:
    if not text:
        return None
    return [float(v) for v in text.split(",") if v.strip()]


def _median_or_single(values: list[float] | None, single: float | None,
                      name: str, interactive: bool) -> float:
    if values:
        med = statistics.median(values)
        if len(values) > 1:
            print(f"  {name}: median of {values} = {med:.3f} (median used)")
        return med
    if single is not None:
        return single
    if interactive:
        while True:
            try:
                return float(input(f"  Enter {name}: ").strip())
            except ValueError:
                print("    Please enter a number.")
    raise ValueError(f"Missing {name}: pass --{name} or --{name}-list (see --help).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AQUA-EDGE: predict one water sample")
    parser.add_argument("--ph", type=float, help="pH reading")
    parser.add_argument("--tds", type=float, help="TDS in ppm (mg/L)")
    parser.add_argument("--turbidity", type=float, help="Turbidity in NTU")
    parser.add_argument("--temp", type=float, default=None, help="Temperature in degC (default 25)")
    parser.add_argument("--ph-list", dest="ph_list",
                        help="Comma-separated repeated pH readings (median-filtered)")
    parser.add_argument("--tds-list", dest="tds_list",
                        help="Comma-separated repeated TDS readings (median-filtered)")
    parser.add_argument("--turbidity-list", dest="turbidity_list",
                        help="Comma-separated repeated turbidity readings (median-filtered)")
    parser.add_argument("--model", choices=list(MODEL_FILES), default=None,
                        help="Override the selected best model (default: from model_metadata.json)")
    args = parser.parse_args(argv)

    interactive = sys.stdin.isatty() and not any(
        v is not None for v in [args.ph, args.tds, args.turbidity,
                                args.ph_list, args.tds_list, args.turbidity_list])
    if interactive:
        print("AQUA-EDGE sample prediction - enter live sensor readings "
              "(or pass --ph/--tds/--turbidity/--temp).")

    try:
        ph_raw = _median_or_single(_parse_list(args.ph_list), args.ph, "ph", interactive)
        tds_raw = _median_or_single(_parse_list(args.tds_list), args.tds, "tds", interactive)
        turb_raw = _median_or_single(_parse_list(args.turbidity_list), args.turbidity,
                                     "turbidity", interactive)
        temp = args.temp if args.temp is not None else (
            float(input("  Enter temperature (degC) [25]: ") or 25) if interactive else 25.0)
    except (ValueError, EOFError) as exc:
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        return 2

    if not (0 <= ph_raw <= 14 and tds_raw >= 0 and turb_raw >= 0 and -10 <= temp <= 60):
        print("INPUT ERROR: readings out of plausible range "
              "(pH 0-14, TDS>=0, Turbidity>=0, temp -10..60 degC).", file=sys.stderr)
        return 2

    ph_c, tds_c = compensate(ph_raw, tds_raw, float(temp))
    turb_f = turb_raw  # single/median-filtered value; no temperature compensation for turbidity

    metadata_path = MODELS_DIR / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) \
        if metadata_path.exists() else {}
    model_name = args.model or metadata.get("best_model_name", "Random Forest")
    if model_name not in MODEL_FILES:
        print(f"MODEL ERROR: unknown model '{model_name}' in model_metadata.json "
              "- rerun 02_train_and_compare.py.", file=sys.stderr)
        return 2
    model_path = MODELS_DIR / MODEL_FILES[model_name]
    if not model_path.exists():
        print(f"MODEL ERROR: {model_path} not found - run 02_train_and_compare.py first.",
              file=sys.stderr)
        return 2
    model = joblib.load(model_path)

    x = pd.DataFrame([[ph_c, tds_c, turb_f]], columns=FEATURES)
    prob_potable = float(model.predict_proba(x)[0][1])
    prediction = int(model.predict(x)[0])
    band = rule_band(ph_c, tds_c, turb_f)

    print("\nResult")
    print(f"Model used            : {model_name} (selected by CV F1 in script 02)")
    print(f"Input (raw)           : pH={ph_raw:.2f}  TDS={tds_raw:.0f} ppm  "
          f"Turbidity={turb_raw:.2f} NTU  Temp={temp:.1f} degC")
    print(f"After compensation    : pH={ph_c:.2f} (to 25 degC)  TDS={tds_c:.0f} ppm (to 25 degC)  "
          f"Turbidity={turb_f:.2f} NTU")
    print(f"ML prediction         : {'POTABLE (1)' if prediction else 'NOT POTABLE (0)'}"
          f"   P(potable) = {prob_potable:.3f}")
    print(f"Egyptian 458/2007 rule: {band.upper()}")

    def status(ok: bool, warn: bool) -> str:
        return "PASS" if ok else ("BORDERLINE" if warn else "FAIL")
    print("Threshold check (Egyptian Decree 458/2007):")
    print(f"  pH        {ph_c:6.2f}  vs 6.5-8.5      -> "
          f"{status(6.5 <= ph_c <= 8.5, 6.0 <= ph_c <= 9.0)}")
    print(f"  TDS       {tds_c:6.0f}  vs <=1000 mg/L  -> "
          f"{status(tds_c <= 1000, tds_c <= 1500)}")
    print(f"  Turbidity {turb_f:6.2f}  vs <=1 NTU     -> "
          f"{status(turb_f <= 1, turb_f <= 5)}")
    print(f"Filtration recommendation: {filtration_recommendation(ph_c, tds_c, turb_f, band)}")

    train_path = PROCESSED_DIR / "train.csv"
    if train_path.exists():
        train = pd.read_csv(train_path)
        mu, sd = train[FEATURES].mean(), train[FEATURES].std().replace(0, 1)
        ref_z = ((train[FEATURES] - mu) / sd).to_numpy()
        query_z = ((x.iloc[0] - mu) / sd).to_numpy()
        dists = ((ref_z - query_z) ** 2).sum(axis=1) ** 0.5
        print("\nClosest training samples (standardised distance):")
        for rank, idx in enumerate(sorted(range(len(dists)), key=dists.__getitem__)[:3], 1):
            nb = train.iloc[idx]
            print(f"  {rank}. {nb['sample_id']} [{nb['group_id']}] label={int(nb['potability'])} "
                  f"pH={nb['ph_compensated']:.2f} TDS={nb['tds_ppm_compensated']:.0f} "
                  f"Turb={nb['turbidity_ntu_filtered']:.2f} (distance {dists[idx]:.2f})")
    print("\nNote: this covers pH, TDS and turbidity only. Microbial safety is not measured by these sensors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
