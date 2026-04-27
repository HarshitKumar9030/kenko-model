from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from download_datasets import UNIFIED_FEATURES, main as download_main

TARGET = "target"
RANDOM_STATE = 42


def _build_preprocessor(feature_names: list[str], include_scaler: bool) -> ColumnTransformer:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if include_scaler:
        steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(
        steps=steps
    )

    return ColumnTransformer(
        transformers=[("num", numeric_transformer, feature_names)],
        remainder="drop",
    )


def build_candidates(feature_names: list[str]) -> dict[str, Pipeline]:
    linear_preprocessor = _build_preprocessor(feature_names, include_scaler=True)
    tree_preprocessor = _build_preprocessor(feature_names, include_scaler=False)

    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", linear_preprocessor),
                (
                    "model",
                    LogisticRegression(max_iter=2500, class_weight="balanced", random_state=RANDOM_STATE),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", tree_preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=320,
                        max_depth=10,
                        min_samples_leaf=4,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("preprocessor", tree_preprocessor),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_depth=6,
                        max_iter=320,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def select_best_model(X_train: pd.DataFrame, y_train: pd.Series, candidates: dict[str, Pipeline]) -> tuple[str, dict]:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    leaderboard: dict[str, dict[str, float]] = {}

    for name, pipeline in candidates.items():
        cv_scores = cross_val_score(pipeline, X_train, y_train, scoring="roc_auc", cv=cv, n_jobs=-1)
        leaderboard[name] = {
            "cv_roc_auc_mean": float(np.mean(cv_scores)),
            "cv_roc_auc_std": float(np.std(cv_scores)),
        }

    best_model_name = max(leaderboard, key=lambda model_name: leaderboard[model_name]["cv_roc_auc_mean"])
    return best_model_name, leaderboard


def build_feature_profile(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    profile: dict[str, dict[str, float]] = {}
    for feature in UNIFIED_FEATURES:
        series = pd.to_numeric(df[feature], errors="coerce")
        profile[feature] = {
            "median": float(series.median()),
            "q05": float(series.quantile(0.05)),
            "q95": float(series.quantile(0.95)),
            "std": float(series.std(ddof=0) if not np.isnan(series.std(ddof=0)) else 0.0),
        }
    return profile


def build_reliability_diagnostics(X: pd.DataFrame, y: pd.Series, metrics: dict, feature_profile: dict) -> dict[str, Any]:
    univariate_auc: dict[str, float] = {}
    for feature in X.columns:
        series = pd.to_numeric(X[feature], errors="coerce")
        if series.notna().sum() < 20 or float(series.nunique(dropna=True)) <= 1:
            univariate_auc[feature] = 0.5
            continue
        filled = series.fillna(series.median())
        auc = roc_auc_score(y, filled)
        univariate_auc[feature] = float(max(auc, 1.0 - auc))

    dominant_feature = max(univariate_auc, key=univariate_auc.get)
    dominant_auc = float(univariate_auc[dominant_feature])
    low_variance_features = [name for name, stats in feature_profile.items() if float(stats.get("std", 0.0)) < 0.05]
    suspicious_performance = (float(metrics.get("roc_auc", 0.0)) >= 0.95) and (dominant_auc >= 0.90)

    caveat = (
        "The model performs very well on structured datasets, but real-world variability is higher. "
        "That is why behavioral signals and AI interpretation are used together with model scores."
    )

    return {
        "dominant_single_feature": dominant_feature,
        "dominant_single_feature_auc": dominant_auc,
        "low_variance_features": low_variance_features,
        "suspicious_performance": suspicious_performance,
        "caveat_message": caveat if suspicious_performance else "",
        "univariate_auc": univariate_auc,
    }



def train_single_model(df: pd.DataFrame, model_name: str, output_dir: Path) -> dict:
    X = df[UNIFIED_FEATURES].copy()
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    candidates = build_candidates(UNIFIED_FEATURES)
    selected_name, leaderboard = select_best_model(X_train, y_train, candidates)

    base_pipeline = clone(candidates[selected_name])
    calibrated_model = CalibratedClassifierCV(estimator=base_pipeline, method="sigmoid", cv=3)
    calibrated_model.fit(X_train, y_train)

    y_pred = calibrated_model.predict(X_test)
    y_proba = calibrated_model.predict_proba(X_test)[:, 1]

    metrics = {
        "risk_head": model_name,
        "selected_model": selected_name,
        "calibration": "sigmoid",
        "samples": int(len(df)),
        "positive_rate": float(np.mean(y)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "brier": float(brier_score_loss(y_test, y_proba)),
    }

    feature_profile = build_feature_profile(df)
    reliability = build_reliability_diagnostics(X, y, metrics, feature_profile)

    model_path = output_dir / f"{model_name}_model.joblib"
    joblib.dump(calibrated_model, model_path)

    return {
        "model_path": str(model_path),
        "metrics": metrics,
        "model_selection": leaderboard,
        "feature_profile": feature_profile,
        "reliability_diagnostics": reliability,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent
    processed_dir = project_root / "data" / "processed"
    model_dir = project_root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    metabolic_path = processed_dir / "metabolic_dataset.csv"
    cardio_path = processed_dir / "cardio_dataset.csv"

    if not metabolic_path.exists() or not cardio_path.exists():
        print("Processed datasets not found. Downloading and mapping datasets first...")
        download_main()

    metabolic_df = pd.read_csv(metabolic_path)
    cardio_df = pd.read_csv(cardio_path)

    metabolic_result = train_single_model(metabolic_df, "metabolic", model_dir)
    cardio_result = train_single_model(cardio_df, "cardio", model_dir)

    training_report = {
        "features": UNIFIED_FEATURES,
        "metabolic": metabolic_result,
        "cardio": cardio_result,
    }

    report_path = model_dir / "training_report.json"
    report_path.write_text(json.dumps(training_report, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"- Metabolic model: {metabolic_result['model_path']}")
    print(f"- Cardio model: {cardio_result['model_path']}")
    print(f"- Report: {report_path}")
    print("\nMetrics:")
    print(json.dumps({
        "metabolic": metabolic_result["metrics"],
        "cardio": cardio_result["metrics"],
    }, indent=2))


if __name__ == "__main__":
    main()
