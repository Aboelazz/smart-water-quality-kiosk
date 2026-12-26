#!/usr/bin/env python3
"""
Preprocess the raw data and write the train/test files.

Reads the baseline and local CSV files from data/raw/. For each reading
it median-filters the sensor channels over 5 consecutive readings from
the same group, corrects pH and TDS to 25 degC, and adds the Decree
458/2007 rule band. Writes combined_processed.csv, train.csv and
test.csv to data/processed/.

Temperature correction:
    TDS at 25 degC = TDS / (1 + 0.02 * (T - 25))
    pH at 25 degC  = pH + 0.003 * (T - 25) * (7 - pH)
Turbidity is not corrected. Rows with no temperature reading are left
uncorrected.

The split uses StratifiedGroupKFold, so no group (site) is in both train
and test. Imputation and scaling are not done here. They are inside the
pipelines in script 02, fitted on training data only.

With --baseline you can pass the real Kaggle reference file instead. It
has no temperature or site column, so temperature is set to 25 degC and
groups are built from blocks of 137 rows. A real Pi log can be passed
with --local. See data/DATA_DICTIONARY.md for the columns.

Run:
    python 01_data_preprocessing.py
    python 01_data_preprocessing.py --baseline data/raw/kaggle_water_potability_3276_reference.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"

REFERENCE_TEMP_C = 25.0
TDS_TEMP_COEFF = 0.02      # about +2% conductivity per degC
PH_TEMP_COEFF = 0.003      # Nernst-slope approximation per degC per pH unit from 7

# Egyptian Decree 458/2007 limits used for the rule-based band
EGYPT = {"ph_low": 6.5, "ph_high": 8.5, "tds_max": 1000.0, "turbidity_max": 1.0}

CORE_COLUMNS = ["sample_id", "source_dataset", "data_origin", "group_id",
                "source_type", "region", "timestamp", "ph", "tds_ppm",
                "turbidity_ntu", "temperature_c", "potability"]
SENSOR_COLUMNS = ["ph", "tds_ppm", "turbidity_ntu", "temperature_c"]
FEATURES = ["ph_compensated", "tds_ppm_compensated", "turbidity_ntu_filtered"]


def _rename_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Map common column-name variants (Kaggle / Pi logs) to the core schema."""

    aliases = {
        "Potability": "potability", "potable": "potability", "label": "potability",
        "Solids": "tds_ppm", "TDS": "tds_ppm", "tds": "tds_ppm",
        "ph_raw": "ph", "pH": "ph", "Turbidity": "turbidity_ntu",
        "turbidity": "turbidity_ntu", "temperature": "temperature_c",
        "temp_c": "temperature_c", "site_id": "group_id", "site": "group_id",
        "source": "source_type",
    }
    # Only rename when the target name is free (e.g. the synthetic baseline
    # already has ``tds_ppm`` alongside its Kaggle twin ``Solids``).
    mapping = {k: v for k, v in aliases.items()
               if k in df.columns and v not in df.columns}
    return df.rename(columns=mapping)


def normalise_baseline(path: Path) -> pd.DataFrame:
    df = _rename_aliases(pd.read_csv(path))
    if df.empty:
        raise ValueError(f"{path.name}: no data rows found")
    missing = [c for c in ["ph", "tds_ppm", "turbidity_ntu", "potability"] if c not in df]
    if missing:
        raise ValueError(f"{path.name}: missing required columns {missing}")
    if "group_id" not in df:  # real Kaggle file has no site/batch identifier
        print("  [baseline] no group_id found - building groups from contiguous "
              "row blocks of 137 (Kaggle has no site column)")
        df["group_id"] = [f"KAGGLE_BLOCK_{i // 137:02d}" for i in range(len(df))]
    if "temperature_c" not in df:  # Kaggle lab data: assume 25 °C reference
        print("  [baseline] no temperature_c found - set to 25.0 degC reference "
              "(temperature compensation factor = 1.0 for these rows)")
        df["temperature_c"] = REFERENCE_TEMP_C
    if "timestamp" not in df:
        df["timestamp"] = pd.date_range("2025-01-01", periods=len(df), freq="6h")
    df["source_dataset"] = df.get("source_dataset", f"baseline_file:{path.name}")
    df["data_origin"] = df.get("data_origin", "external_file")
    for col in ["sample_id", "source_type", "region"]:
        if col not in df:
            df[col] = [f"{col}-{i}" for i in range(len(df))]
    return df


def normalise_local(path: Path) -> pd.DataFrame:
    df = _rename_aliases(pd.read_csv(path))
    if df.empty:
        raise ValueError(f"{path.name}: no data rows found")
    missing = [c for c in CORE_COLUMNS if c not in df and c not in
               ("source_dataset", "data_origin", "source_type", "region", "sample_id")]
    if missing:
        raise ValueError(f"{path.name}: missing required columns {missing} "
                         "(see DATA_DICTIONARY.md for the Pi log format)")
    df["source_dataset"] = df.get("source_dataset", f"local_file:{path.name}")
    df["data_origin"] = df.get("data_origin", "local_sensor_log")
    if "sample_id" not in df:
        df["sample_id"] = [f"LC-{i + 1:03d}" for i in range(len(df))]
    for col in ["source_type", "region"]:
        if col not in df:
            df[col] = "local_sensor"
    return df


# Signal processing
def median_filter(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Centred rolling median per group (consecutive readings from one site)."""
    df = df.sort_values(["group_id", "timestamp"]).reset_index(drop=True)
    for col in SENSOR_COLUMNS:
        filtered = (
            df.groupby("group_id")[col]
            .transform(lambda s: s.rolling(window, center=True, min_periods=1).median())
        )
        df[f"{col}_filtered"] = filtered
    return df


def temperature_compensate(df: pd.DataFrame) -> pd.DataFrame:
    """Correct filtered TDS/pH to 25 °C; turbidity needs no compensation."""
    temp = df["temperature_c_filtered"]
    delta = temp - REFERENCE_TEMP_C
    df["tds_ppm_compensated"] = df["tds_ppm_filtered"] / (1 + TDS_TEMP_COEFF * delta)
    df["ph_compensated"] = (
        df["ph_filtered"] + PH_TEMP_COEFF * delta * (7.0 - df["ph_filtered"])
    )
    df["turbidity_ntu_compensated"] = df["turbidity_ntu_filtered"]
    # No temperature reading: keep the filtered value (treated as 25 degC).
    no_temp = temp.isna()
    df.loc[no_temp, "tds_ppm_compensated"] = df.loc[no_temp, "tds_ppm_filtered"]
    df.loc[no_temp, "ph_compensated"] = df.loc[no_temp, "ph_filtered"]
    return df


def rule_based_band(df: pd.DataFrame) -> pd.Series:
    """Egyptian Decree 458/2007 style 3-band classification on compensated values."""
    ph, tds, turb = df["ph_compensated"], df["tds_ppm_compensated"], df["turbidity_ntu_filtered"]

    severe = ((ph < 6.0) | (ph > 9.0) | (tds > 1500) | (turb > 5)).fillna(False)
    moderate = (
        ((ph >= 6.0) & (ph < EGYPT["ph_low"]))
        | ((ph > EGYPT["ph_high"]) & (ph <= 9.0))
        | ((tds > EGYPT["tds_max"]) & (tds <= 1500))
        | ((turb > EGYPT["turbidity_max"]) & (turb <= 5))
    ).fillna(False)
    n_moderate = (
        (((ph >= 6.0) & (ph < 6.5)) | ((ph > 8.5) & (ph <= 9.0))).astype(float)
        + (((tds > 1000) & (tds <= 1500))).astype(float)
        + (((turb > 1) & (turb <= 5))).astype(float)
    )
    band = np.where(severe | (n_moderate >= 2), "unsafe",
                    np.where(moderate, "borderline", "potable"))
    return pd.Series(band, index=df.index, name="rule_based_band")


def main() -> None:
    parser = argparse.ArgumentParser(description="AQUA-EDGE preprocessing (script 01)")
    parser.add_argument("--baseline", type=Path,
                        default=ROOT / "data" / "raw" / "baseline_3276_synthetic_kiosk.csv")
    parser.add_argument("--local", type=Path,
                        default=ROOT / "data" / "raw" / "local_sensor_52_samples.csv")
    parser.add_argument("--median-window", type=int, default=5)
    args = parser.parse_args()

    print("Loading raw data ...")
    baseline = normalise_baseline(args.baseline)
    local = normalise_local(args.local)
    print(f"  baseline : {len(baseline):,} rows  ({baseline['data_origin'].iloc[0]})")
    print(f"  local    : {len(local):,} rows  ({local['group_id'].nunique()} sites)")

    df = pd.concat([baseline, local], ignore_index=True, sort=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["potability"] = df["potability"].astype(int)

    print(f"Median filtering (window={args.median_window}, per group) ...")
    df = median_filter(df, window=args.median_window)
    print("Temperature compensation to 25 degC ...")
    df = temperature_compensate(df)
    df["rule_based_band"] = rule_based_band(df)

    keep = CORE_COLUMNS + [f"{c}_filtered" for c in SENSOR_COLUMNS] + [
        "ph_compensated", "tds_ppm_compensated", "turbidity_ntu_compensated",
        "rule_based_band"]
    df = df[[c for c in keep if c in df.columns]]

    # Take the first grouped fold whose test part has at least two local
    # sites, so unseen local sites end up in the test set.
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    is_local = df["data_origin"].str.contains("local", case=False).fillna(False)
    train_idx = test_idx = None
    for tr_idx, te_idx in sgkf.split(df, df["potability"], groups=df["group_id"]):
        test_local_sites = df.iloc[te_idx].loc[is_local.iloc[te_idx], "group_id"].nunique()
        if test_local_sites >= 2:
            train_idx, test_idx = tr_idx, te_idx
            break
    if train_idx is None:  # fallback: plain first fold
        train_idx, test_idx = next(sgkf.split(df, df["potability"], groups=df["group_id"]))
    train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
    overlap = set(train["group_id"]) & set(test["group_id"])
    assert not overlap, f"GROUP LEAKAGE: groups in both splits: {overlap}"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "combined_processed.csv", index=False)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    summary = {
        "n_baseline": int(len(baseline)), "n_local": int(len(local)),
        "n_combined": int(len(df)), "n_train": int(len(train)), "n_test": int(len(test)),
        "n_groups_total": int(df["group_id"].nunique()),
        "n_groups_train": int(train["group_id"].nunique()),
        "n_groups_test": int(test["group_id"].nunique()),
        "group_overlap_train_test": sorted(overlap),
        "potable_rate_combined": round(float(df["potability"].mean()), 4),
        "potable_rate_train": round(float(train["potability"].mean()), 4),
        "potable_rate_test": round(float(test["potability"].mean()), 4),
        "features": FEATURES,
        "egyptian_thresholds_decree458_2007": EGYPT,
        "median_window": args.median_window,
    }
    (PROCESSED_DIR / "preprocessing_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nCombined : {len(df):,} rows | train {len(train):,} | test {len(test):,}")
    print(f"Groups   : {summary['n_groups_total']} total "
          f"({summary['n_groups_train']} train / {summary['n_groups_test']} test, overlap = none)")
    print(f"Potable  : combined {summary['potable_rate_combined']:.1%} | "
          f"train {summary['potable_rate_train']:.1%} | test {summary['potable_rate_test']:.1%}")
    print(f"Rule bands:\n{df['rule_based_band'].value_counts().to_string()}")
    print(f"Saved -> {PROCESSED_DIR}/combined_processed.csv, train.csv, test.csv")


if __name__ == "__main__":
    main()
