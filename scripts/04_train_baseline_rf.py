#!/usr/bin/env python3
"""
Step 4: Train Slidewise Random Forest v1 with Temporal Holdout Validation (Zero Leakage).

Follows exact SIH PPT ML Architecture:
  - StandardScaler -> RandomForestClassifier (15 features)
  - Output: 0-100% probability (48h risk horizon)
  - Risk Tiers: LOW (0-25%), MODERATE (25-50%), HIGH (50-75%), CRITICAL (75-100%)
  - Transparent Explainability: Top-5 feature importances printed & saved in model metadata.

Usage:
    python scripts/04_train_baseline_rf.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "training_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = [
    # 5 Weather
    "rain_24h_mm", "rain_48h_mm", "rain_72h_mm", "rain_7d_mm", "humidity_mean_pct",
    # 5 Geology / Static
    "elevation_m", "slope_deg", "relief_500m_m", "soil_clay_pct", "gsi_suscept_proxy",
    # 5 History
    "prior_slides_10km_1yr", "prior_slides_10km_5yr", "prior_slides_25km_all",
    "days_since_last_slide", "is_monsoon_month",
]


def classify_risk(prob_pct: float) -> str:
    if prob_pct >= 75.0:
        return "CRITICAL"
    if prob_pct >= 50.0:
        return "HIGH"
    if prob_pct >= 25.0:
        return "MODERATE"
    return "LOW"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} missing. Run scripts 01 -> 03 first.")

    df = pd.read_csv(DATA_PATH)
    df["dt"] = pd.to_datetime(df["event_date"])
    df = df.sort_values("dt").reset_index(drop=True)

    # Strict temporal split (80% older events train, 20% newest events test)
    split_idx = int(len(df) * 0.80)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train, y_train = train_df[FEATURE_COLS], train_df["landslide"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["landslide"]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    roc = roc_auc_score(y_test, probs)
    pr_auc = average_precision_score(y_test, probs)

    print(f"\n=== Slidewise RF v1 Temporal Holdout Evaluation ===")
    print(f"Train rows: {len(train_df)} (up to {train_df['event_date'].max()})")
    print(f"Test  rows: {len(test_df)} (from  {test_df['event_date'].min()})")
    print(f"ROC-AUC   : {roc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}\n")
    print(classification_report(y_test, preds, target_names=["No Slide", "Landslide"]))

    importances = pipe.named_steps["rf"].feature_importances_
    ranked = sorted(zip(FEATURE_COLS, importances), key=lambda x: x[1], reverse=True)
    print("Top-5 Feature Importances:")
    for feat, imp in ranked[:5]:
        print(f"  - {feat:24s}: {imp:.4f}")

    model_path = MODEL_DIR / "slidewise_rf_v1.joblib"
    joblib.dump(pipe, model_path)

    meta = {
        "model_version": "v1.0.0",
        "features": FEATURE_COLS,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "roc_auc": round(float(roc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "top_5_features": [{"feature": f, "importance": round(float(v), 4)} for f, v in ranked[:5]],
    }
    (MODEL_DIR / "model_v1_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved model -> {model_path}")


if __name__ == "__main__":
    main()
