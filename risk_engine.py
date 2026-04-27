from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

SCHEMA_FEATURES = [
    "age",
    "bmi",
    "glucose",
    "blood_pressure",
    "activity_level",
    "diet_quality",
    "sleep_hours",
    "fatigue",
    "smoking",
]

DEFAULTS = {
    "age": 30.0,
    "bmi": 25.0,
    "glucose": 100.0,
    "blood_pressure": 120.0,
    "activity_level": 0.5,
    "diet_quality": 0.5,
    "sleep_hours": 7.0,
    "fatigue": 0.0,
    "smoking": 0.0,
}

GLUCOSE_CONTEXTS = {"fasting", "random", "unknown"}

YOUNG_AGE_THRESHOLD = 25.0
YOUNG_CARDIO_SCALE = 0.6
YOUNG_NON_SMOKER_CARDIO_CAP = 0.35


@dataclass(frozen=True)
class CoreRisks:
    metabolic_risk: float
    cardio_risk: float
    cardio_risk_raw: float
    cardio_risk_calibration: dict[str, bool]
    nutritional_deficiency_risk: float
    overall_risk: float


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def _get_glucose_context(payload: Mapping[str, Any]) -> str:
    raw_context = str(payload.get("glucose_context", "unknown")).strip().lower()
    if raw_context not in GLUCOSE_CONTEXTS:
        return "unknown"
    return raw_context


def _apply_aliases(payload: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(payload)

    if "activity_level" not in merged and "activity" in merged:
        merged["activity_level"] = merged["activity"]

    if "smoking" not in merged and "smoke" in merged:
        smoke_raw = str(merged.get("smoke", "")).strip().lower()
        if smoke_raw in {"yes", "true", "1", "current", "regular"}:
            merged["smoking"] = 1.0
        elif smoke_raw in {"never", "no", "false", "0"}:
            merged["smoking"] = 0.0
        else:
            merged["smoking"] = merged["smoke"]

    if "blood_pressure" not in merged:
        if "systolic" in merged:
            merged["blood_pressure"] = merged["systolic"]
        elif "diastolic" in merged:
            # Approximation fallback when only diastolic is available.
            merged["blood_pressure"] = _to_float(merged["diastolic"], 80.0) + 40.0

    return merged


def _normalize_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    merged = _apply_aliases(payload)

    normalized = {
        "age": float(np.clip(_to_float(merged.get("age"), DEFAULTS["age"]), 0.0, 120.0)),
        "bmi": float(np.clip(_to_float(merged.get("bmi"), DEFAULTS["bmi"]), 10.0, 60.0)),
        "glucose": float(np.clip(_to_float(merged.get("glucose"), DEFAULTS["glucose"]), 50.0, 400.0)),
        "blood_pressure": float(
            np.clip(_to_float(merged.get("blood_pressure"), DEFAULTS["blood_pressure"]), 60.0, 250.0)
        ),
        "activity_level": _clip01(_to_float(merged.get("activity_level"), DEFAULTS["activity_level"])),
        "diet_quality": _clip01(_to_float(merged.get("diet_quality"), DEFAULTS["diet_quality"])),
        "sleep_hours": float(np.clip(_to_float(merged.get("sleep_hours"), DEFAULTS["sleep_hours"]), 0.0, 24.0)),
        "fatigue": _clip01(_to_float(merged.get("fatigue"), DEFAULTS["fatigue"])),
        "smoking": _clip01(_to_float(merged.get("smoking"), DEFAULTS["smoking"])),
    }
    normalized["glucose_context"] = _get_glucose_context(merged)
    return normalized


def _glucose_for_model(payload: Mapping[str, Any]) -> float:
    glucose = _to_float(payload.get("glucose"), DEFAULTS["glucose"])
    context = _get_glucose_context(payload)

    # Random readings are usually higher than fasting values.
    if context == "random":
        return float(np.clip(glucose - 20.0, 70.0, 300.0))
    if context == "unknown":
        return float(np.clip(glucose - 10.0, 70.0, 300.0))
    return float(np.clip(glucose, 70.0, 300.0))


def _coerce_features(payload: Mapping[str, Any]) -> pd.DataFrame:
    normalized = _normalize_payload(payload)
    row = {
        "age": normalized["age"],
        "bmi": normalized["bmi"],
        "glucose": _glucose_for_model(normalized),
        "blood_pressure": normalized["blood_pressure"],
        "activity_level": normalized["activity_level"],
        "diet_quality": normalized["diet_quality"],
        "sleep_hours": normalized["sleep_hours"],
        "fatigue": normalized["fatigue"],
        "smoking": normalized["smoking"],
    }
    return pd.DataFrame([row], columns=SCHEMA_FEATURES)


def _is_high_glucose(payload: Mapping[str, Any]) -> bool:
    glucose = _to_float(payload.get("glucose"), DEFAULTS["glucose"])
    context = _get_glucose_context(payload)
    if context == "fasting":
        return glucose >= 126
    if context == "random":
        return glucose >= 200
    return glucose >= 140


def _is_borderline_glucose(payload: Mapping[str, Any]) -> bool:
    glucose = _to_float(payload.get("glucose"), DEFAULTS["glucose"])
    context = _get_glucose_context(payload)
    if context == "fasting":
        return 100 <= glucose < 126
    if context == "random":
        return 140 <= glucose < 200
    return 110 <= glucose < 140


def _glucose_context_note(payload: Mapping[str, Any]) -> str:
    context = _get_glucose_context(payload)
    if context in {"fasting", "random"}:
        return ""
    return "Fasting sample recommended for highest accuracy."


def _nutrition_risk(payload: Mapping[str, Any]) -> float:
    diet_quality = _to_float(payload.get("diet_quality"), DEFAULTS["diet_quality"])
    sleep_hours = _to_float(payload.get("sleep_hours"), DEFAULTS["sleep_hours"])
    activity = _to_float(payload.get("activity_level"), DEFAULTS["activity_level"])
    fatigue = _to_float(payload.get("fatigue"), DEFAULTS["fatigue"])

    sleep_penalty = max(0.0, (7.0 - sleep_hours) / 3.0)
    score = (
        0.45 * (1.0 - np.clip(diet_quality, 0.0, 1.0))
        + 0.2 * np.clip(sleep_penalty, 0.0, 1.0)
        + 0.2 * np.clip(1.0 - activity, 0.0, 1.0)
        + 0.15 * np.clip(fatigue, 0.0, 1.0)
    )
    return float(np.clip(score, 0.0, 1.0))


def _top_risk_factors(payload: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []

    if _is_high_glucose(payload):
        reasons.append("elevated glucose")
    elif _is_borderline_glucose(payload):
        reasons.append("borderline glucose")

    if _to_float(payload.get("blood_pressure"), DEFAULTS["blood_pressure"]) >= 135:
        reasons.append("high blood pressure")
    if _to_float(payload.get("bmi"), DEFAULTS["bmi"]) >= 30:
        reasons.append("high BMI")
    if _to_float(payload.get("activity_level"), DEFAULTS["activity_level"]) <= 0.3:
        reasons.append("low activity level")
    if _to_float(payload.get("diet_quality"), DEFAULTS["diet_quality"]) <= 0.3:
        reasons.append("poor diet quality")
    if _to_float(payload.get("smoking"), DEFAULTS["smoking"]) >= 1:
        reasons.append("smoking")

    return reasons[:3]


def _factor_breakdown(payload: Mapping[str, Any]) -> list[dict[str, float | str]]:
    age = _to_float(payload.get("age"), DEFAULTS["age"])
    bmi = _to_float(payload.get("bmi"), DEFAULTS["bmi"])
    glucose = _to_float(payload.get("glucose"), DEFAULTS["glucose"])
    bp = _to_float(payload.get("blood_pressure"), DEFAULTS["blood_pressure"])
    activity = _to_float(payload.get("activity_level"), DEFAULTS["activity_level"])
    diet = _to_float(payload.get("diet_quality"), DEFAULTS["diet_quality"])
    sleep = _to_float(payload.get("sleep_hours"), DEFAULTS["sleep_hours"])
    fatigue = _to_float(payload.get("fatigue"), DEFAULTS["fatigue"])
    smoking = _to_float(payload.get("smoking"), DEFAULTS["smoking"])
    context = _get_glucose_context(payload)

    if context == "fasting":
        glucose_pressure = np.clip((glucose - 95.0) / 45.0, 0.0, 1.0)
    elif context == "random":
        glucose_pressure = np.clip((glucose - 130.0) / 80.0, 0.0, 1.0)
    else:
        glucose_pressure = np.clip((glucose - 110.0) / 70.0, 0.0, 1.0)

    if sleep < 7.0:
        sleep_pressure = np.clip((7.0 - sleep) / 3.0, 0.0, 1.0)
    elif sleep > 9.5:
        sleep_pressure = np.clip((sleep - 9.5) / 3.0, 0.0, 0.6)
    else:
        sleep_pressure = 0.0

    pressures = {
        "age": float(np.clip((age - 35.0) / 40.0, 0.0, 1.0)),
        "bmi": float(np.clip((bmi - 24.9) / 10.0, 0.0, 1.0)),
        "glucose": float(glucose_pressure),
        "blood pressure": float(np.clip((bp - 120.0) / 40.0, 0.0, 1.0)),
        "activity level": float(np.clip((0.7 - activity) / 0.7, 0.0, 1.0)),
        "diet quality": float(np.clip((0.7 - diet) / 0.7, 0.0, 1.0)),
        "sleep hours": float(sleep_pressure),
        "fatigue": float(np.clip(fatigue, 0.0, 1.0)),
        "smoking": float(np.clip(smoking, 0.0, 1.0)),
    }

    weights = {
        "age": 0.8,
        "bmi": 1.0,
        "glucose": 1.2,
        "blood pressure": 1.1,
        "activity level": 0.9,
        "diet quality": 0.8,
        "sleep hours": 0.6,
        "fatigue": 0.7,
        "smoking": 1.2,
    }

    weighted = {name: float(pressures[name] * weights[name]) for name in pressures}
    active = {name: value for name, value in weighted.items() if value > 1e-6}

    if not active:
        return []

    total = sum(active.values())
    if total <= 0.0:
        return []

    breakdown = [
        {"factor": name, "contribution": float((value / total) * 100.0)}
        for name, value in active.items()
    ]
    breakdown.sort(key=lambda item: float(item["contribution"]), reverse=True)
    return breakdown[:3]


def _risk_band(score: float) -> str:
    if score < 0.35:
        return "low"
    if score < 0.65:
        return "moderate"
    return "high"


def _recommended_actions(payload: Mapping[str, Any], risks: Mapping[str, float], factors: list[str]) -> list[str]:
    actions: list[str] = []

    if risks["metabolic_risk"] >= 0.6:
        actions.append("Reduce refined carbs and sugary drinks; add 25-30 minutes of daily walking.")
    if risks["cardio_risk"] >= 0.6:
        actions.append("Start blood pressure tracking at home and reduce salt intake.")
    if risks["nutritional_deficiency_risk"] >= 0.5:
        actions.append("Increase protein, iron-rich foods, and leafy vegetables during the week.")

    if _to_float(payload.get("sleep_hours"), DEFAULTS["sleep_hours"]) < 6.5:
        actions.append("Target 7-8 hours of sleep with fixed sleep and wake times.")
    if _to_float(payload.get("activity_level"), DEFAULTS["activity_level"]) <= 0.3:
        actions.append("Add moderate activity 5 days per week (walking, cycling, or similar).")
    if _to_float(payload.get("smoking"), DEFAULTS["smoking"]) >= 1:
        actions.append("Plan smoking reduction and cessation support.")

    if not actions and not factors:
        actions.append("Maintain current routine and re-check risks weekly to monitor trends.")

    return list(dict.fromkeys(actions))[:5]


def _suggested_tests(payload: Mapping[str, Any], risks: Mapping[str, float]) -> list[str]:
    tests: list[str] = []

    if risks["metabolic_risk"] >= 0.55 or _is_high_glucose(payload):
        tests.extend(["Fasting glucose", "HbA1c"])
    elif _is_borderline_glucose(payload):
        context = _get_glucose_context(payload)
        if context == "random":
            tests.append("Fasting glucose follow-up")
        elif context == "unknown":
            tests.append("Repeat glucose with sample type noted (fasting vs random)")

    if risks["cardio_risk"] >= 0.55 or _to_float(payload.get("blood_pressure"), DEFAULTS["blood_pressure"]) >= 135:
        tests.extend(["Lipid profile", "ECG", "Blood pressure follow-up"])

    if risks["nutritional_deficiency_risk"] >= 0.5:
        tests.extend(["CBC", "Vitamin D", "Vitamin B12"])

    return list(dict.fromkeys(tests))[:6]


def _summary_line(overall_risk: float, top_factors: list[str]) -> str:
    band = _risk_band(overall_risk)
    if top_factors:
        return f"Overall risk is {band}. Main drivers: {', '.join(top_factors)}."
    return f"Overall risk is {band} with no dominant red-flag factors from current inputs."


@lru_cache(maxsize=4)
def _load_models(model_dir_str: str) -> tuple[Any, Any]:
    model_dir = Path(model_dir_str)
    metabolic_model = joblib.load(model_dir / "metabolic_model.joblib")
    cardio_model = joblib.load(model_dir / "cardio_model.joblib")
    return metabolic_model, cardio_model


@lru_cache(maxsize=4)
def _load_training_report(model_dir_str: str) -> dict[str, Any]:
    report_path = Path(model_dir_str) / "training_report.json"
    if not report_path.exists():
        return {}

    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _get_head_profile(report: Mapping[str, Any], head_name: str) -> dict[str, dict[str, float]]:
    return dict(report.get(head_name, {}).get("feature_profile", {}))


def _get_head_reliability(report: Mapping[str, Any], head_name: str) -> dict[str, Any]:
    return dict(report.get(head_name, {}).get("reliability_diagnostics", {}))


def _confidence_score(payload: Mapping[str, Any], feature_profile: Mapping[str, dict[str, float]]) -> float:
    if not feature_profile:
        return 0.6

    penalties: list[float] = []
    for feature in SCHEMA_FEATURES:
        stats = feature_profile.get(feature)
        if not stats:
            continue

        if feature == "glucose":
            value = _glucose_for_model(payload)
        else:
            value = _to_float(payload.get(feature), DEFAULTS[feature])

        q05 = _to_float(stats.get("q05"), DEFAULTS[feature])
        q95 = _to_float(stats.get("q95"), DEFAULTS[feature])
        std = max(_to_float(stats.get("std"), 0.0), 1e-3)

        range_penalty = 0.0
        if value < q05:
            range_penalty = min(1.0, (q05 - value) / (2.0 * std))
        elif value > q95:
            range_penalty = min(1.0, (value - q95) / (2.0 * std))

        penalties.append(float(range_penalty))

    if not penalties:
        return 0.6

    confidence = 1.0 - float(np.mean(penalties))
    return float(np.clip(confidence, 0.2, 0.98))


def _confidence_label(confidence: float) -> str:
    if confidence >= 0.8:
        return "high"
    if confidence >= 0.6:
        return "medium"
    return "low"


def _phenotype_signature(payload: Mapping[str, Any], risks: Mapping[str, float]) -> str:
    glucose = _to_float(payload.get("glucose"), DEFAULTS["glucose"])
    bp = _to_float(payload.get("blood_pressure"), DEFAULTS["blood_pressure"])
    bmi = _to_float(payload.get("bmi"), DEFAULTS["bmi"])
    activity = _to_float(payload.get("activity_level"), DEFAULTS["activity_level"])
    sleep = _to_float(payload.get("sleep_hours"), DEFAULTS["sleep_hours"])

    if risks["metabolic_risk"] >= 0.65 and glucose >= 140:
        return "glycemic_strain_profile"
    if risks["cardio_risk"] >= 0.65 and bp >= 135:
        return "vascular_pressure_profile"
    if activity <= 0.3 and sleep < 6.5:
        return "recovery_debt_profile"
    if bmi >= 30 and risks["metabolic_risk"] >= 0.5:
        return "weight_inflammation_profile"
    return "balanced_transition_profile"


def _calibrate_cardio_risk(payload: Mapping[str, Any], cardio_risk: float) -> tuple[float, dict[str, bool]]:
    age = _to_float(payload.get("age"), DEFAULTS["age"])
    smoking = _to_float(payload.get("smoking"), DEFAULTS["smoking"])
    blood_pressure = _to_float(payload.get("blood_pressure"), DEFAULTS["blood_pressure"])
    activity = _to_float(payload.get("activity_level"), DEFAULTS["activity_level"])

    adjusted = float(np.clip(cardio_risk, 0.0, 1.0))

    age_scale_applied = False
    young_non_smoker_cap_applied = False

    if age < YOUNG_AGE_THRESHOLD:
        adjusted *= YOUNG_CARDIO_SCALE
        age_scale_applied = True

    if age < YOUNG_AGE_THRESHOLD and smoking < 1.0 and blood_pressure < 130 and activity >= 0.6:
        adjusted *= 0.9

    if age < YOUNG_AGE_THRESHOLD and smoking < 1.0 and adjusted > YOUNG_NON_SMOKER_CARDIO_CAP:
        adjusted = YOUNG_NON_SMOKER_CARDIO_CAP
        young_non_smoker_cap_applied = True

    return float(np.clip(adjusted, 0.0, 1.0)), {
        "age_scale_applied": age_scale_applied,
        "young_non_smoker_cap_applied": young_non_smoker_cap_applied,
    }


def _predict_core(payload: Mapping[str, Any], metabolic_model: Any, cardio_model: Any) -> CoreRisks:
    features = _coerce_features(payload)

    metabolic_risk = float(metabolic_model.predict_proba(features)[0, 1])
    raw_cardio_risk = float(cardio_model.predict_proba(features)[0, 1])
    cardio_risk, cardio_calibration = _calibrate_cardio_risk(payload, raw_cardio_risk)
    nutrition_risk = _nutrition_risk(payload)

    overall_risk = float(np.clip((0.4 * metabolic_risk) + (0.4 * cardio_risk) + (0.2 * nutrition_risk), 0.0, 1.0))

    return CoreRisks(
        metabolic_risk=metabolic_risk,
        cardio_risk=cardio_risk,
        cardio_risk_raw=raw_cardio_risk,
        cardio_risk_calibration=cardio_calibration,
        nutritional_deficiency_risk=nutrition_risk,
        overall_risk=overall_risk,
    )


def _build_intervention_scenarios(payload: Mapping[str, Any]) -> list[tuple[str, dict[str, float], str]]:
    return [
        (
            "sleep_recovery",
            {
                "sleep_hours": max(_to_float(payload.get("sleep_hours"), DEFAULTS["sleep_hours"]), 7.5),
                "fatigue": max(0.0, _to_float(payload.get("fatigue"), DEFAULTS["fatigue"]) - 0.5),
            },
            "Increase sleep consistency and recovery.",
        ),
        (
            "movement_nutrition_boost",
            {
                "activity_level": min(1.0, _to_float(payload.get("activity_level"), DEFAULTS["activity_level"]) + 0.3),
                "diet_quality": min(1.0, _to_float(payload.get("diet_quality"), DEFAULTS["diet_quality"]) + 0.25),
                "bmi": max(18.5, _to_float(payload.get("bmi"), DEFAULTS["bmi"]) - 1.0),
            },
            "Improve activity and meal quality.",
        ),
        (
            "metabolic_reset",
            {
                "glucose": max(70.0, _to_float(payload.get("glucose"), DEFAULTS["glucose"]) * 0.85),
                "blood_pressure": max(
                    95.0,
                    _to_float(payload.get("blood_pressure"), DEFAULTS["blood_pressure"]) * 0.92,
                ),
                "bmi": max(18.5, _to_float(payload.get("bmi"), DEFAULTS["bmi"]) * 0.95),
            },
            "Target glucose, pressure, and weight control.",
        ),
    ]


def _simulate_interventions(
    payload: Mapping[str, Any],
    baseline_overall_risk: float,
    metabolic_model: Any,
    cardio_model: Any,
) -> list[dict[str, Any]]:
    outcomes: list[dict[str, Any]] = []

    for scenario_id, changes, description in _build_intervention_scenarios(payload):
        simulated_payload = dict(payload)
        simulated_payload.update(changes)

        sim_core = _predict_core(simulated_payload, metabolic_model, cardio_model)
        improvement = float(np.clip(baseline_overall_risk - sim_core.overall_risk, -1.0, 1.0))

        outcomes.append(
            {
                "scenario": scenario_id,
                "description": description,
                "estimated_overall_risk": sim_core.overall_risk,
                "estimated_improvement": improvement,
                "estimated_improvement_pct": float(improvement * 100.0),
            }
        )

    outcomes.sort(key=lambda item: float(item["estimated_improvement"]), reverse=True)
    return outcomes


def _resolve_model_dir(model_dir: str | Path) -> Path:
    resolved = Path(model_dir)
    if not resolved.is_absolute():
        resolved = Path(__file__).resolve().parent / resolved
    return resolved.resolve()


def predict_risks(payload: Mapping[str, Any], model_dir: str | Path = "models") -> dict[str, Any]:
    normalized_payload = _normalize_payload(payload)

    resolved_model_dir = _resolve_model_dir(model_dir)
    metabolic_model, cardio_model = _load_models(str(resolved_model_dir))
    training_report = _load_training_report(str(resolved_model_dir))

    core = _predict_core(normalized_payload, metabolic_model, cardio_model)

    factor_breakdown = _factor_breakdown(normalized_payload)
    top_factors = [
        str(item.get("factor", "")).strip()
        for item in factor_breakdown
        if str(item.get("factor", "")).strip()
    ]
    if not top_factors:
        top_factors = _top_risk_factors(normalized_payload)

    component_risks = {
        "metabolic_risk": core.metabolic_risk,
        "cardio_risk": core.cardio_risk,
        "nutritional_deficiency_risk": core.nutritional_deficiency_risk,
    }

    metabolic_profile = _get_head_profile(training_report, "metabolic")
    cardio_profile = _get_head_profile(training_report, "cardio")
    metabolic_reliability = _get_head_reliability(training_report, "metabolic")
    cardio_reliability = _get_head_reliability(training_report, "cardio")

    confidence = float(
        np.clip(
            (0.5 * _confidence_score(normalized_payload, metabolic_profile))
            + (0.5 * _confidence_score(normalized_payload, cardio_profile)),
            0.0,
            1.0,
        )
    )

    intervention_simulation = _simulate_interventions(
        normalized_payload,
        core.overall_risk,
        metabolic_model,
        cardio_model,
    )

    suspicious_flag = bool(metabolic_reliability.get("suspicious_performance", False)) or bool(
        cardio_reliability.get("suspicious_performance", False)
    )

    caveat_message = ""
    if suspicious_flag:
        caveat_message = str(
            metabolic_reliability.get("caveat_message")
            or cardio_reliability.get("caveat_message")
            or ""
        )

    return {
        "metabolic_risk": core.metabolic_risk,
        "cardio_risk": core.cardio_risk,
        "cardio_risk_raw": core.cardio_risk_raw,
        "cardio_risk_calibration": core.cardio_risk_calibration,
        "nutritional_deficiency_risk": core.nutritional_deficiency_risk,
        "overall_risk": core.overall_risk,
        "risk_band": _risk_band(core.overall_risk),
        "confidence_score": confidence,
        "confidence_level": _confidence_label(confidence),
        "phenotype_signature": _phenotype_signature(normalized_payload, component_risks),
        "model_reliability": {
            "suspicious_performance": suspicious_flag,
            "metabolic_dominant_feature": metabolic_reliability.get("dominant_single_feature", ""),
            "cardio_dominant_feature": cardio_reliability.get("dominant_single_feature", ""),
            "caveat_message": caveat_message,
        },
        "glucose_context": _get_glucose_context(normalized_payload),
        "glucose_context_note": _glucose_context_note(normalized_payload),
        "factor_breakdown": factor_breakdown,
        "top_factors": top_factors,
        "recommended_actions": _recommended_actions(normalized_payload, component_risks, top_factors),
        "suggested_tests": _suggested_tests(normalized_payload, component_risks),
        "intervention_simulation": intervention_simulation,
        "insight_summary": _summary_line(core.overall_risk, top_factors),
    }


if __name__ == "__main__":
    sample_input = {
        "age": 38,
        "bmi": 31.2,
        "glucose": 158,
        "blood_pressure": 142,
        "activity_level": 0.2,
        "diet_quality": 0.25,
        "sleep_hours": 5.8,
        "fatigue": 1,
        "smoking": 0,
    }
    print(predict_risks(sample_input))
