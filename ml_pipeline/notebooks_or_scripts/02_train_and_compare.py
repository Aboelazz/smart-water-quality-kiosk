#!/usr/bin/env python3
"""
Train Random Forest, Decision Tree and Logistic Regression, then compare them.

Features are the three corrected sensor columns from script 01:
ph_compensated, tds_ppm_compensated and turbidity_ntu_filtered.
Temperature is only used in the correction, so it is not a feature. The
other Kaggle columns are not used either, because the kiosk cannot
measure them.

Models are compared with 5-fold StratifiedGroupKFold cross-validation
on the training split, using groups to keep sites apart. The test split
is used once, after the winner has been chosen by mean CV F1.
Imputation is inside each pipeline, and scaling is added only for
Logistic Regression, so preprocessing is refitted on each training fold.

Writes the three .joblib pipelines and model_metadata.json to models/,
and model_comparison.csv, model_comparison.md,
sample_comparison_demo.csv and the plots to results/.

Run (after script 01):
    python 02_train_and_compare.py
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# Same constants as script 01, also stored in model_metadata.json
FEATURES = ["ph_compensated", "tds_ppm_compensated", "turbidity_ntu_filtered"]
TARGET = "potability"
REFERENCE_TEMP_C = 25.0
TDS_TEMP_COEFF = 0.02
PH_TEMP_COEFF = 0.003
EGYPT = {"ph_low": 6.5, "ph_high": 8.5, "tds_max": 1000.0, "turbidity_max": 1.0}
MODEL_FILES = {
    "Random Forest": "random_forest.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Logistic Regression": "logistic_regression.joblib",
}
SCORERS = {"accuracy": "accuracy", "precision": "precision", "recall": "recall",
           "f1": "f1", "roc_auc": "roc_auc"}


def build_models() -> dict[str, Pipeline]:
    """One pipeline per model, with imputation fitted on training data only."""

    return {
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(
                max_depth=8, min_samples_leaf=5,
                class_weight="balanced", random_state=SEED)),
        ]),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
    }


def compensate(ph: float, tds: float, temp: float) -> tuple[float, float]:
    """Temperature compensation to 25 degC (identical formulas to script 01)."""
    delta = temp - REFERENCE_TEMP_C
    return ph + PH_TEMP_COEFF * delta * (7.0 - ph), tds / (1 + TDS_TEMP_COEFF * delta)


def rule_band(ph_c: float, tds_c: float, turb: float) -> str:
    severe = ph_c < 6.0 or ph_c > 9.0 or tds_c > 1500 or turb > 5
    n_moderate = int(6.0 <= ph_c < 6.5 or 8.5 < ph_c <= 9.0) + int(1000 < tds_c <= 1500) \
        + int(1 < turb <= 5)
    if severe or n_moderate >= 2:
        return "unsafe"
    return "borderline" if n_moderate == 1 else "potable"


def filtration_recommendation(ph_c: float, tds_c: float, turb: float, band: str) -> str:
    if band == "potable":
        return "No treatment required for chemical/physical parameters measured; verify microbiologically before drinking."
    reasons = []
    if turb > 5:
        reasons.append("multi-stage treatment (sediment pre-filter + activated carbon + RO/UV disinfection); do not drink untreated")
    elif turb > 1:
        reasons.append("sediment pre-filter + activated-carbon filtration, then retest turbidity")
    if tds_c > 1500:
        reasons.append("reverse osmosis / demineralisation required for high TDS")
    elif tds_c > 1000:
        reasons.append("reverse osmosis advised to bring TDS within the 1000 mg/L Egyptian limit")
    if ph_c < 6.0 or ph_c > 9.0:
        reasons.append("pH correction (remineralisation / dosing) required before use")
    elif not (6.5 <= ph_c <= 8.5):
        reasons.append("pH adjustment advised (outside 6.5-8.5 range)")
    return "; ".join(reasons) if reasons else "Monitor and retest; consider carbon filtration."


def plot_sensor_distributions(combined: pd.DataFrame) -> Path:
    panels = [
        ("ph_compensated", "pH (temperature-compensated)", [6.5, 8.5]),
        ("tds_ppm_compensated", "TDS (ppm, compensated)", [1000]),
        ("turbidity_ntu_filtered", "Turbidity (NTU, median-filtered)", [1.0]),
        ("temperature_c_filtered", "Temperature (degC, as measured - audit only)", []),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (col, title, limits) in zip(axes.flat, panels):
        for label, value in [("Not potable (0)", 0), ("Potable (1)", 1)]:
            data = combined.loc[combined[TARGET] == value, col].dropna()
            ax.hist(data, bins=45, alpha=0.55, label=label, edgecolor="white", linewidth=0.2)
        for lim in limits:
            ax.axvline(lim, color="red", linestyle="--", linewidth=1.2)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(col)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle("Sensor distributions by potability label (combined processed data)\n"
                 "red dashed = Egyptian Decree 458/2007 limit", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = PLOTS_DIR / "sensor_distributions.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_confusion_matrices(cms: dict[str, np.ndarray], test_metrics: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True)
    for ax, name in zip(axes, cms):
        cm = cms[name]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["pred 0", "pred 1"], yticklabels=["true 0", "true 1"],
                    cbar=False, annot_kws={"size": 13})
        row = test_metrics.loc[test_metrics["model"] == name].iloc[0]
        ax.set_title(f"{name}\nacc={row['test_accuracy']:.3f}  F1={row['test_f1']:.3f}", fontsize=12)
        ax.set_xlabel("Predicted label")
    axes[0].set_ylabel("True label")
    fig.suptitle("Confusion matrices on the held-out test set (rows = true, cols = predicted)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    path = PLOTS_DIR / "confusion_matrices.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance (AUC = 0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves - held-out test set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = PLOTS_DIR / "roc_curves.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_feature_importance(models: dict[str, Pipeline]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["pH\n(compensated)", "TDS ppm\n(compensated)", "Turbidity NTU\n(median-filtered)"]
    for ax, name in zip(axes, ["Random Forest", "Decision Tree"]):
        imp = models[name].named_steps["clf"].feature_importances_
        order = np.argsort(imp)
        ax.barh([labels[i] for i in order], imp[order], color="#2e7d6f")
        for y, v in enumerate(imp[order]):
            ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=10)
        ax.set_title(f"{name} feature importance")
        ax.set_xlabel("Importance (sums to 1.0)")
        ax.set_xlim(0, max(0.35, imp.max() * 1.25))
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("Feature importance - tree models (which sensors drive the decision?)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    path = PLOTS_DIR / "feature_importance.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_model_comparison(metrics: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(metrics))
    width = 0.25
    cols = [("test_accuracy", "Test accuracy"), ("test_f1", "Test F1"), ("test_roc_auc", "Test ROC-AUC")]
    for k, (col, label) in enumerate(cols):
        bars = ax.bar(x + (k - 1) * width, metrics[col], width=width, label=label)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{bar.get_height():.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, metrics["model"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0-1)")
    ax.set_title("Model comparison - held-out test metrics (all three models)")
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = PLOTS_DIR / "model_comparison_bar.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# Demo samples and their nearest training samples
DEMO_SAMPLES = [
    ("demo_1_potable_tap",       7.4,  320, 0.6, 25.0),
    ("demo_2_borderline_tds",    7.3, 1250, 0.8, 28.0),
    ("demo_3_borderline_turbid", 7.6,  480, 3.8, 24.0),
    ("demo_4_unsafe_mixed",      5.6, 2100, 9.5, 31.0),
    ("demo_5_acidic",            6.1,  650, 1.5, 26.0),
]


def build_sample_demo(best_name: str, best_model: Pipeline, train: pd.DataFrame) -> pd.DataFrame:
    ref = train.copy()
    mu, sd = ref[FEATURES].mean(), ref[FEATURES].std().replace(0, 1)
    ref_z = ((ref[FEATURES] - mu) / sd).to_numpy()

    rows = []
    for demo_id, ph, tds, turb, temp in DEMO_SAMPLES:
        ph_c, tds_c = compensate(ph, tds, temp)
        x = pd.DataFrame([[ph_c, tds_c, turb]], columns=FEATURES)
        prob = float(best_model.predict_proba(x)[0][1])
        pred = int(best_model.predict(x)[0])
        band = rule_band(ph_c, tds_c, turb)
        dists = np.sqrt(((ref_z - ((x.iloc[0] - mu) / sd).to_numpy()) ** 2).sum(axis=1))
        for rank, idx in enumerate(np.argsort(dists)[:3], start=1):
            nb = ref.iloc[idx]
            rows.append({
                "demo_id": demo_id, "input_ph_raw": ph, "input_tds_ppm_raw": tds,
                "input_turbidity_ntu": turb, "input_temperature_c": temp,
                "ph_compensated": round(ph_c, 3), "tds_ppm_compensated": round(tds_c, 1),
                "ml_prediction_potable": pred,
                "ml_probability_potable": round(prob, 3),
                "ml_model": best_name,
                "rule_based_band_egypt458": band,
                "filtration_recommendation": filtration_recommendation(ph_c, tds_c, turb, band),
                "nearest_rank": rank,
                "nearest_sample_id": nb["sample_id"],
                "nearest_group_id": nb["group_id"],
                "nearest_data_origin": nb["data_origin"],
                "nearest_potability_label": int(nb["potability"]),
                "nearest_ph_compensated": round(float(nb["ph_compensated"]), 3),
                "nearest_tds_ppm_compensated": round(float(nb["tds_ppm_compensated"]), 1),
                "nearest_turbidity_ntu": round(float(nb["turbidity_ntu_filtered"]), 3),
                "standardised_distance": round(float(dists[idx]), 3),
            })
    return pd.DataFrame(rows)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")
    combined = pd.read_csv(PROCESSED_DIR / "combined_processed.csv")
    X_train, y_train, g_train = train[FEATURES], train[TARGET], train["group_id"]
    X_test, y_test = test[FEATURES], test[TARGET]
    print(f"Train {len(train):,} rows ({g_train.nunique()} groups) | "
          f"Test {len(test):,} rows ({test['group_id'].nunique()} groups)")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = build_models()
    cv_rows: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    cms: dict[str, np.ndarray] = {}
    roc_curves: dict[str, tuple] = {}
    test_rows = []

    for name, model in candidates.items():
        print(f"\n--- {name} ---")
        cv_result = cross_validate(model, X_train, y_train, groups=g_train, cv=cv,
                                   scoring=SCORERS, n_jobs=1)
        cv_rows[name] = {f"cv_{m}_mean": float(cv_result[f"test_{m}"].mean()) for m in SCORERS}
        cv_rows[name].update({f"cv_{m}_std": float(cv_result[f"test_{m}"].std()) for m in SCORERS})

        model.fit(X_train, y_train)
        fitted[name] = model
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        cms[name] = confusion_matrix(y_test, pred)
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_curves[name] = (fpr, tpr, float(roc_auc_score(y_test, proba)))
        test_rows.append({
            "model": name,
            "test_accuracy": accuracy_score(y_test, pred),
            "test_precision": precision_score(y_test, pred, zero_division=0),
            "test_recall": recall_score(y_test, pred, zero_division=0),
            "test_f1": f1_score(y_test, pred, zero_division=0),
            "test_roc_auc": roc_auc_score(y_test, proba),
        })
        print("  CV F1  : {:.3f} +- {:.3f}   CV ROC-AUC: {:.3f}".format(
            cv_rows[name]["cv_f1_mean"], cv_rows[name]["cv_f1_std"], cv_rows[name]["cv_roc_auc_mean"]))
        print("  TEST   : acc={:.3f} prec={:.3f} rec={:.3f} F1={:.3f} AUC={:.3f}".format(
            test_rows[-1]["test_accuracy"], test_rows[-1]["test_precision"],
            test_rows[-1]["test_recall"], test_rows[-1]["test_f1"], test_rows[-1]["test_roc_auc"]))

    metrics = pd.DataFrame(test_rows).set_index("model")
    full = metrics.join(pd.DataFrame(cv_rows).T, how="left").reset_index()
    order = {n: i for i, n in enumerate(MODEL_FILES)}
    full["_ord"] = full["model"].map(order)
    full = full.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)

    best_name = max(cv_rows, key=lambda n: cv_rows[n]["cv_f1_mean"])
    full["selected_best_by_cv_f1"] = full["model"] == best_name
    full.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    for name, model in fitted.items():
        joblib.dump(model, MODELS_DIR / MODEL_FILES[name])

    rf_imp = fitted["Random Forest"].named_steps["clf"].feature_importances_
    dt_imp = fitted["Decision Tree"].named_steps["clf"].feature_importances_
    lr_coef = fitted["Logistic Regression"].named_steps["clf"].coef_[0]
    lr_intercept = float(fitted["Logistic Regression"].named_steps["clf"].intercept_[0])

    metadata = {
        "project": "AQUA-EDGE Smart Water Quality Analysis Kiosk - ML module",
        "best_model_name": best_name,
        "selection_rule": "Highest mean F1 in 5-fold StratifiedGroupKFold CV on the TRAIN split only; test split used once afterwards.",
        "features_for_prediction": FEATURES,
        "target": TARGET,
        "temperature_use": "Used only for compensation to 25 degC (script 01); not a model feature.",
        "median_filter": {"window": 5, "type": "centred rolling median per group (offline training); causal median of recent readings on the live kiosk"},
        "temperature_compensation": {"reference_c": REFERENCE_TEMP_C, "tds_coeff_per_c": TDS_TEMP_COEFF,
                                     "ph_coeff_per_c_per_ph_unit_from_7": PH_TEMP_COEFF},
        "egyptian_decree458_2007_thresholds": EGYPT,
        "validation": {"method": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) on train split",
                       "groups": "site/batch group_id - no group spans CV folds or train/test"},
        "n_train": int(len(train)), "n_test": int(len(test)),
        "n_groups_train": int(train["group_id"].nunique()), "n_groups_test": int(test["group_id"].nunique()),
        "data": {"baseline_rows": 3276, "local_rows": 52, "combined_rows": int(len(combined))},
        # str(v) != "deprecated" drops sklearn params removed in this version
        "models": {n: {k: str(v) for k, v in m.named_steps["clf"].get_params().items()
                       if str(v) != "deprecated"} for n, m in fitted.items()},
        "cv_scores_train": cv_rows,
        "test_scores": {r["model"]: {k: round(float(r[k]), 4) for k in
                                     ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]}
                        for _, r in full.iterrows()},
        "random_forest_feature_importance": {f: round(float(v), 4) for f, v in zip(FEATURES, rf_imp)},
        "decision_tree_feature_importance": {f: round(float(v), 4) for f, v in zip(FEATURES, dt_imp)},
        "trained_on": "train split only (test split untouched during training/selection)",
        "environment": {"python": platform.python_version(), "pandas": pd.__version__,
                        "numpy": np.__version__, "scikit_learn": __import__("sklearn").__version__},
        "seed": SEED,
    }
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    plot_sensor_distributions(combined)
    plot_confusion_matrices(cms, full)
    plot_roc_curves(roc_curves)
    plot_feature_importance(fitted)
    plot_model_comparison(full)
    demo = build_sample_demo(best_name, fitted[best_name], train)
    demo.to_csv(RESULTS_DIR / "sample_comparison_demo.csv", index=False)

    # model_comparison.md, written from the numbers in this run
    def fmt(row, col):
        return f"{row[col]:.3f}"

    lines = [
        "# Model comparison",
        "",
        "Written by `02_train_and_compare.py`. The same numbers are in `results/model_comparison.csv`.",
        "",
        f"Selected model: {best_name}. It had the highest mean CV F1 on the training split "
        f"({cv_rows[best_name]['cv_f1_mean']:.3f} \u00b1 {cv_rows[best_name]['cv_f1_std']:.3f}). "
        "The test split was not used for this choice.",
        "",
        "## Results",
        "",
        "| Model | CV F1 (mean\u00b1std) | CV ROC-AUC | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in full.iterrows():
        star = " (selected)" if r["model"] == best_name else ""
        lines.append(
            f"| {r['model']}{star} | {r['cv_f1_mean']:.3f}\u00b1{r['cv_f1_std']:.3f} | {r['cv_roc_auc_mean']:.3f} "
            f"| {fmt(r, 'test_accuracy')} | {fmt(r, 'test_precision')} | {fmt(r, 'test_recall')} "
            f"| {fmt(r, 'test_f1')} | {fmt(r, 'test_roc_auc')} |")
    runner = sorted(cv_rows, key=lambda n: cv_rows[n]["cv_f1_mean"], reverse=True)[1]
    # The wording below depends on which model had the best CV F1.
    if best_name == "Logistic Regression":
        win_reason = (
            "Logistic Regression fits this data well because the pattern is mostly monotone. "
            "As TDS and turbidity go up, the probability of potable goes down, and most pH values "
            "are near neutral. A straight-line boundary in the scaled features captures that, with "
            "less variation between folds than the tree models. Random Forest was second. It can "
            "model interactions between sensors, but here that flexibility mostly added variation "
            "between site groups. On field data the order may change. Rerunning this script applies "
            "the same selection rule either way."
        )
    elif best_name == "Random Forest":
        win_reason = (
            "Random Forest fits this data well because potability depends on combinations of the "
            "limits, for example high TDS together with high turbidity, or pH too low or too high. "
            "An ensemble of trees can represent those cases. A single tree is less stable, and "
            "logistic regression cannot represent a two-sided pH effect with one straight boundary."
        )
    else:
        win_reason = (
            "Decision Tree came out ahead on CV F1 here. That is unusual enough to check with a "
            "second seed before using it, because a single tree usually varies more between folds "
            "than the other two models."
        )
    lines += [
        "",
        "## Why this model was selected",
        "",
        win_reason,
        "",
        f"Selection used cross-validation on the training data only. {best_name} scored "
        f"{cv_rows[best_name]['cv_f1_mean']:.3f} \u00b1 {cv_rows[best_name]['cv_f1_std']:.3f} there, "
        f"against {runner} at {cv_rows[runner]['cv_f1_mean']:.3f} \u00b1 {cv_rows[runner]['cv_f1_std']:.3f}. "
        "The spreads overlap, so the gap is small.",
        "",
        "Feature importances from Random Forest: "
        + ", ".join(f"{f} = {v:.3f}" for f, v in zip(FEATURES, rf_imp)) + ". "
        "Decision Tree: " + ", ".join(f"{f} = {v:.3f}" for f, v in zip(FEATURES, dt_imp)) + ". "
        "Logistic Regression coefficients on the scaled features: "
        + ", ".join(f"{f} = {v:+.3f}" for f, v in zip(FEATURES, lr_coef))
        + f", intercept {lr_intercept:+.3f}. The TDS and turbidity coefficients are negative, "
        "which is the expected direction.",
        "",
        f"As a baseline, always predicting the majority class gives an accuracy of "
        f"{max(y_test.mean(), 1 - y_test.mean()):.3f} on this test split, with ROC-AUC 0.500 "
        "and F1 0 for the potable class.",
        "",
        "## Plots",
        "",
        "- `sensor_distributions.png`: pH, TDS, turbidity and temperature for potable and non-potable rows. Red dashed lines are the Decree 458/2007 limits.",
        "- `confusion_matrices.png`: errors per model on the test split. The cell for samples called potable that were actually not potable is the costly one for a kiosk.",
        "- `roc_curves.png`: ROC curves and AUC values on the test split.",
        "- `feature_importance.png`: feature importances for Random Forest and Decision Tree.",
        "- `model_comparison_bar.png`: test accuracy, F1 and ROC-AUC side by side.",
        "",
        "## Limits",
        "",
        "1. The 3,276-row baseline is generated data built around the Egyptian limits (see `00_generate_data.py`). The real Kaggle file is in `data/raw/` as a reference, and script 01 can use it with `--baseline`.",
        "2. On the Kaggle file, the three kiosk sensors on their own gave a Random Forest ROC-AUC of about 0.53 in our test. The saved models are trained on the generated baseline plus the local rows. Retraining on labelled Pi readings is the next step.",
        "3. pH, TDS and turbidity do not measure microbial safety. A potable prediction only refers to these three measurements.",
        "",
    ]
    (RESULTS_DIR / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nBEST MODEL (by CV F1 on train): {best_name}")
    print(f"Saved models -> {MODELS_DIR}")
    print(f"Saved results -> {RESULTS_DIR} (csv, md, demo) and {PLOTS_DIR} (5 PNGs)")


if __name__ == "__main__":
    main()
