#!/usr/bin/env python3
"""
Generate the two raw data files in data/raw/.

baseline_3276_synthetic_kiosk.csv has 3,276 generated rows in the Kaggle
water potability layout, plus the columns the kiosk records (group_id,
timestamp, temperature_c). local_sensor_52_samples.csv has 52 generated
rows from 8 sites, in the format a real Pi log would use.

The baseline is generated, not measured. We tested the real Kaggle file
with only the three kiosk sensors and got a Random Forest ROC-AUC of
about 0.53, so the model is trained on data built around the Decree
458/2007 limits (pH 6.5 to 8.5, TDS up to 1000 mg/L, turbidity up to
1 NTU). Every row is marked with data_origin so the source is clear.
The real Kaggle file is kept in data/raw/ as a reference and can be
re-downloaded with --download-kaggle.

Generation uses seed 42, so rerunning this script recreates the same
files. There are 24 groups (4 source types in 6 regions), each with its
own offset on pH, TDS and turbidity. Samples are drawn in blocks of 8 to
16 with the same scenario (good, borderline or poor), because water
quality at a source does not change randomly at every reading. That also
makes the median filter in script 01 meaningful. Labels are drawn with
probability 0.92, 0.45 or 0.08 for the three scenarios, since real
potability also depends on things the sensors cannot see. Spikes (about
1.5% per channel) and missing values are added to the raw readings.

Run:
    python 00_generate_data.py
    python 00_generate_data.py --download-kaggle
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
BASELINE_N = 3276
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Scenario centres, relative to Egyptian Decree 458/2007
# (pH 6.5-8.5, TDS <= 1000 mg/L, Turbidity <= 1 NTU)
SCENARIOS = {
    #          pH_mu  pH_sd   TDS_med  TDS_logsd  Turb_med Turb_logsd  P(potable)
    "good":       (7.4,   0.35,    350,     0.45,      0.6,      0.50,       0.92),
    "borderline": (7.2,   0.60,    750,     0.50,      1.8,      0.55,       0.45),
    "poor":       (7.0,   0.90,   1400,     0.55,      4.5,      0.60,       0.08),
}
SCENARIO_P = [0.40, 0.32, 0.28]  # good / borderline / poor
SCENARIO_NAMES = ["good", "borderline", "poor"]

SOURCE_TYPES = ["treated_tap", "groundwater_well", "surface_river", "storage_tank"]
REGIONS = ["Cairo", "Giza", "Alexandria", "Mansoura", "Assiut", "Aswan"]


def _spike_mask(rng: np.random.Generator, n: int, rate: float) -> np.ndarray:
    return rng.random(n) < rate


def generate_baseline(rng: np.random.Generator) -> pd.DataFrame:
    """Generate the 3,276-row synthetic baseline mirroring Kaggle structure."""

    groups = [(s, r) for s in SOURCE_TYPES for r in REGIONS]  # 24 groups
    rows_per_group = [BASELINE_N // len(groups)] * len(groups)
    for i in range(BASELINE_N - sum(rows_per_group)):
        rows_per_group[i] += 1

    records: list[dict] = []
    sample_idx = 0
    for g, ((source_type, region), n_g) in enumerate(zip(groups, rows_per_group)):
        group_id = f"G{g + 1:02d}_{source_type}_{region}"
        # Per-group offsets, so readings from one site resemble each other.
        ph_off = rng.normal(0, 0.20)
        tds_off = rng.normal(0, 0.25)       # on log scale
        turb_off = rng.normal(0, 0.30)      # on log scale
        temp_off = rng.normal(0, 1.5)
        start = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(g * 9))

        # Water quality at one source persists over consecutive readings:
        # draw the latent scenario in blocks of 8-16 samples (≈2-4 days at
        # 6 h intervals) instead of per-sample, so each group is a genuine
        # sensor time-series and the median filter in script 01 is valid.
        scenario_blocks: list[str] = []
        while len(scenario_blocks) < n_g:
            scen_b = str(rng.choice(SCENARIO_NAMES, p=SCENARIO_P))
            scenario_blocks.extend([scen_b] * int(rng.integers(8, 17)))
        scenario_blocks = scenario_blocks[:n_g]

        for i in range(n_g):
            sample_idx += 1
            scen = scenario_blocks[i]
            ph_mu, ph_sd, tds_med, tds_sd, turb_med, turb_sd, p_pot = SCENARIOS[scen]

            ph = float(np.clip(rng.normal(ph_mu + ph_off, ph_sd), 5.0, 9.8))
            tds = float(np.clip(np.exp(rng.normal(np.log(tds_med) + tds_off, tds_sd)), 50, 4000))
            turb = float(np.clip(np.exp(rng.normal(np.log(turb_med) + turb_off, turb_sd)), 0.05, 25))
            temp = float(np.clip(rng.normal(25 + temp_off, 2.8), 12, 40))
            potability = int(rng.random() < p_pot)

            # Kaggle-like columns. They stay in the raw file only; the model does
            # not use them because the kiosk cannot measure them.
            hardness = float(np.clip(80 + 0.16 * tds + rng.normal(0, 25), 40, 900))
            conductivity = float(tds / 0.64 * np.exp(rng.normal(0, 0.08)))
            sulfate = float(np.clip(0.12 * tds + rng.normal(0, 20), 20, 800))
            chloramines = float(np.clip(rng.normal(7.0, 1.6), 0.2, 15))
            organic_carbon = float(np.clip(rng.normal(14 + (4 if scen == "poor" else 0), 3), 2, 35))
            trihalomethanes = float(np.clip(rng.normal(66, 16), 0, 150))

            records.append(
                {
                    "sample_id": f"BL-{sample_idx:06d}",
                    "source_dataset": "synthetic_baseline_kaggle_mirror",
                    "data_origin": "synthetic_representative",
                    "group_id": group_id,
                    "source_type": source_type,
                    "region": region,
                    "timestamp": start + pd.Timedelta(hours=int(i * 6), minutes=int(rng.integers(0, 59))),
                    "ph": ph,
                    "tds_ppm": tds,
                    "turbidity_ntu": turb,
                    "temperature_c": temp,
                    "Hardness": hardness,
                    "Solids": tds,  # Kaggle name for TDS in ppm
                    "Chloramines": chloramines,
                    "Sulfate": sulfate,
                    "Conductivity": conductivity,
                    "Organic_carbon": organic_carbon,
                    "Trihalomethanes": trihalomethanes,
                    "potability": potability,
                    "quality_scenario": scen,
                }
            )

    df = pd.DataFrame(records)

    # Add spikes and missing values to the raw readings.
    n = len(df)
    # Spikes in about 1.5% of readings per channel. Script 01 removes them.
    m = _spike_mask(rng, n, 0.015)
    df.loc[m, "ph"] = np.clip(df.loc[m, "ph"] + rng.uniform(1.5, 3.0, m.sum()), 0, 12)
    m = _spike_mask(rng, n, 0.015)
    df.loc[m, "tds_ppm"] = df.loc[m, "tds_ppm"] * rng.uniform(2.5, 4.0, m.sum())
    df.loc[m, "Solids"] = df.loc[m, "tds_ppm"]
    m = _spike_mask(rng, n, 0.015)
    df.loc[m, "turbidity_ntu"] = df.loc[m, "turbidity_ntu"] * rng.uniform(3.0, 5.0, m.sum())

    # Missing values. Script 02 imputes them inside the pipelines.
    for col, rate in [("ph", 0.04), ("tds_ppm", 0.015), ("turbidity_ntu", 0.015),
                      ("temperature_c", 0.01), ("Sulfate", 0.05), ("Trihalomethanes", 0.03)]:
        mask = _spike_mask(rng, n, rate)
        df.loc[mask, col] = np.nan
    df.loc[df["tds_ppm"].isna(), "Solids"] = np.nan

    return df.sort_values(["group_id", "timestamp"]).reset_index(drop=True)


# Local representative sensor logs (52 samples, 8 sites)
# site_id, source_type, region, n, scenario weights [good, borderline, poor],
# pH mean, TDS median, Turbidity median
LOCAL_SITES = [
    ("L01_treated_tap_Cairo",    "treated_tap",    "Cairo",     7, [0.85, 0.15, 0.00], 7.4,  320, 0.7),
    ("L02_tap_Giza",             "treated_tap",    "Giza",      7, [0.70, 0.30, 0.00], 7.3,  410, 0.9),
    ("L03_Nile_surface",         "surface_river",  "Cairo",     7, [0.10, 0.40, 0.50], 7.6,  260, 6.5),
    ("L04_groundwater_well",     "groundwater_well", "Assiut",  7, [0.25, 0.50, 0.25], 7.1,  950, 1.4),
    ("L05_storage_tank",         "storage_tank",   "Mansoura",  6, [0.30, 0.50, 0.20], 7.0,  620, 2.2),
    ("L06_home_filter",          "treated_tap",    "Alexandria", 6, [0.90, 0.10, 0.00], 7.5,  210, 0.4),
    ("L07_RO_purified",          "treated_tap",    "Cairo",     6, [0.95, 0.05, 0.00], 7.2,  120, 0.2),
    ("L08_bottled_reference",    "bottled",        "Giza",      6, [0.95, 0.05, 0.00], 7.6,  180, 0.3),
]


def generate_local(rng: np.random.Generator) -> pd.DataFrame:
    records: list[dict] = []
    idx = 0
    for site_id, source_type, region, n_g, weights, ph_mu, tds_med, turb_med in LOCAL_SITES:
        site_ph_off, site_tds_off, site_turb_off = rng.normal(0, 0.1), rng.normal(0, 0.15), rng.normal(0, 0.2)
        start = pd.Timestamp("2026-01-10 08:00") + pd.Timedelta(days=int(rng.integers(0, 20)))
        for i in range(n_g):
            idx += 1
            scen = rng.choice(SCENARIO_NAMES, p=weights)
            _, _, _, _, _, _, p_pot = SCENARIOS[scen]
            records.append(
                {
                    "sample_id": f"LC-{idx:03d}",
                    "source_dataset": "local_sensor_simulated_representative",
                    "data_origin": "simulated_local_representative",
                    "group_id": site_id,
                    "source_type": source_type,
                    "region": region,
                    "timestamp": start + pd.Timedelta(minutes=int(i * 45)),
                    "ph": float(np.clip(rng.normal(ph_mu + site_ph_off, 0.18), 5.5, 9.2)),
                    "tds_ppm": float(np.clip(np.exp(rng.normal(np.log(tds_med) + site_tds_off, 0.18)), 40, 3500)),
                    "turbidity_ntu": float(np.clip(np.exp(rng.normal(np.log(turb_med) + site_turb_off, 0.25)), 0.05, 20)),
                    "temperature_c": float(np.clip(rng.normal(26, 2.5), 15, 38)),
                    "potability": int(rng.random() < p_pot),
                    "quality_scenario": scen,
                }
            )
    df = pd.DataFrame(records)

    # Add a few spikes and missing readings, as a real sensor stream would have.
    n = len(df)
    for col, how in [("ph", "add"), ("tds_ppm", "mul"), ("turbidity_ntu", "mul")]:
        mask = _spike_mask(rng, n, 0.04)
        if how == "add":
            df.loc[mask, col] = np.clip(df.loc[mask, col] + rng.uniform(1.5, 2.5, mask.sum()), 0, 12)
        elif col == "tds_ppm":
            df.loc[mask, col] *= rng.uniform(2.5, 3.5, mask.sum())
        else:
            df.loc[mask, col] *= rng.uniform(3.0, 4.5, mask.sum())
    for col, count in [("ph", 2), ("temperature_c", 1)]:
        pos = rng.choice(n, size=count, replace=False)
        df.iloc[pos, df.columns.get_loc(col)] = np.nan
    return df


def download_kaggle_reference(dest: Path) -> None:
    """Download the real Kaggle Water Potability CSV from a public mirror."""
    import urllib.request

    url = ("https://raw.githubusercontent.com/Sarthak-1408/Water-Potability/"
           "refs/heads/main/water_potability.csv")
    print(f"Downloading Kaggle reference CSV from:\n  {url}")
    import shutil

    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(dest, "wb") as out:  # noqa: S310 - fixed public URL above
            shutil.copyfileobj(response, out)
    except OSError as exc:
        print(f"Download failed: {exc}")
        return
    df = pd.read_csv(dest)
    print(f"Saved {dest.name}: shape={df.shape} (expected 3276 x 10)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--download-kaggle", action="store_true",
                        help="Also (re)download the real Kaggle reference CSV.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    baseline = generate_baseline(rng)
    local = generate_local(rng)
    baseline_path = RAW_DIR / "baseline_3276_synthetic_kiosk.csv"
    local_path = RAW_DIR / "local_sensor_52_samples.csv"
    baseline.to_csv(baseline_path, index=False)
    local.to_csv(local_path, index=False)
    print(f"Baseline : {baseline_path.name}  rows={len(baseline)}  "
          f"potable={baseline['potability'].mean():.1%}")
    print(f"Local    : {local_path.name}  rows={len(local)}  "
          f"potable={local['potability'].mean():.1%}  groups={local['group_id'].nunique()} sites")

    if args.download_kaggle:
        download_kaggle_reference(RAW_DIR / "kaggle_water_potability_3276_reference.csv")


if __name__ == "__main__":
    main()
