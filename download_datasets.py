from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

DATASETS = {
    "diabetes": {
        "openml_name": "diabetes",
        "openml_version": 1,
        "filename": "diabetes_openml.csv",
    },
    "diabetes130us": {
        "openml_name": "diabetes130us",
        "openml_version": 1,
        "filename": "diabetes130us_openml.csv",
    },
    "heart": {
        "openml_name": "heart-disease",
        "openml_version": 1,
        "filename": "heart_disease_openml.csv",
    },
    "heart_failure": {
        "openml_name": "heart_failure_clinical_records",
        "openml_version": 1,
        "filename": "heart_failure_openml.csv",
    },
}

UNIFIED_FEATURES = [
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


def download_file(dataset_name: str, dataset_version: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = fetch_openml(name=dataset_name, version=dataset_version, as_frame=True, parser="auto").frame
    frame.to_csv(out_path, index=False)


def map_diabetes_to_unified(raw_path: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_path)

    glucose = df["plas"].replace(0, np.nan)
    blood_pressure = df["pres"].replace(0, np.nan)
    bmi = df["mass"].replace(0, np.nan)
    age = pd.to_numeric(df["age"], errors="coerce").fillna(45.0)

    sleep_hours = (
        8.1
        - (0.010 * glucose.fillna(100.0))
        - (0.030 * (bmi.fillna(26.0) - 25.0))
        + (0.004 * (age - 45.0))
    ).clip(5.0, 8.5)

    activity_level = (
        0.95
        - (0.02 * (bmi.fillna(26.0) - 22.0))
        - (0.0015 * (glucose.fillna(100.0) - 100.0))
    ).clip(0.1, 0.95)

    smoking_proxy = ((age >= 50.0) & (blood_pressure.fillna(120.0) >= 135.0)).astype(float)

    mapped = pd.DataFrame(
        {
            "age": age,
            "bmi": bmi,
            "glucose": glucose,
            "blood_pressure": blood_pressure,
            "activity_level": activity_level,
            "diet_quality": np.where(glucose >= 160, 0.2, np.where(glucose >= 120, 0.5, 0.8)),
            "sleep_hours": sleep_hours,
            "fatigue": (glucose >= 140).astype(float),
            "smoking": smoking_proxy,
            "target": (df["class"].astype(str) == "tested_positive").astype(int),
            "source": "diabetes",
        }
    )
    return mapped


def _age_bucket_to_midpoint(age_series: pd.Series) -> pd.Series:
    buckets = age_series.astype(str).str.extract(r"\[(\d+)-(\d+)\)")
    low = pd.to_numeric(buckets[0], errors="coerce")
    high = pd.to_numeric(buckets[1], errors="coerce")
    return (low + high) / 2.0


def map_diabetes130us_to_unified(raw_path: Path, max_rows: int = 10000) -> pd.DataFrame:
    df = pd.read_csv(raw_path, low_memory=False)

    age = _age_bucket_to_midpoint(df["age"]).fillna(55.0)
    a1c_map = {"None": np.nan, "Norm": 5.4, ">7": 7.5, ">8": 8.8}
    glucose_map = {"None": np.nan, "Norm": 100.0, ">200": 220.0, ">300": 320.0}

    a1c = df["A1Cresult"].astype(str).map(a1c_map)
    glucose = df["max_glu_serum"].astype(str).map(glucose_map)

    informative_rows = (~a1c.isna()) | (~glucose.isna())
    df = df.loc[informative_rows].copy()
    age = age.loc[informative_rows]
    a1c = a1c.loc[informative_rows]
    glucose = glucose.loc[informative_rows]

    if len(df) > max_rows:
        sampled_idx = df.sample(n=max_rows, random_state=42).index
        df = df.loc[sampled_idx]
        age = age.loc[sampled_idx]
        a1c = a1c.loc[sampled_idx]
        glucose = glucose.loc[sampled_idx]
    num_diagnoses = pd.to_numeric(df["number_diagnoses"], errors="coerce").fillna(5.0)
    num_emergency = pd.to_numeric(df["number_emergency"], errors="coerce").fillna(0.0)
    num_inpatient = pd.to_numeric(df["number_inpatient"], errors="coerce").fillna(0.0)
    num_meds = pd.to_numeric(df["num_medications"], errors="coerce").fillna(10.0)
    stay_days = pd.to_numeric(df["time_in_hospital"], errors="coerce").fillna(3.0)

    diabetes_med = (df["diabetesMed"].astype(str) == "Yes").astype(float)
    insulin = (df["insulin"].astype(str) != "No").astype(float)

    bmi_proxy = 24.5 + (2.5 * diabetes_med) + (1.5 * (num_diagnoses >= 8).astype(float)) + (1.0 * insulin)
    blood_pressure_proxy = 112.0 + (0.35 * age) + (4.0 * diabetes_med)
    activity_level = (1.0 - (0.08 * num_emergency) - (0.05 * num_inpatient) - (0.01 * num_meds)).clip(0.05, 1.0)
    sleep_hours = (7.5 - (0.2 * num_emergency) - (0.1 * num_inpatient)).clip(4.0, 8.5)

    diet_quality = np.where(
        a1c >= 8.0,
        0.2,
        np.where(a1c >= 7.0, 0.4, np.where(glucose >= 200.0, 0.3, 0.65)),
    )

    fatigue = ((num_emergency > 0) | (num_inpatient > 0) | (stay_days >= 7.0)).astype(float)
    smoking_proxy = (
        (pd.to_numeric(df["diag_1"], errors="coerce").between(490, 496, inclusive="both"))
        | (pd.to_numeric(df["diag_2"], errors="coerce").between(490, 496, inclusive="both"))
        | ((age >= 65.0) & (num_diagnoses >= 8.0))
    ).astype(float)

    # Use readmission burden as target to avoid direct glucose->label leakage.
    target = (df["readmitted"].astype(str) != "NO").astype(int)

    mapped = pd.DataFrame(
        {
            "age": age,
            "bmi": bmi_proxy,
            "glucose": glucose,
            "blood_pressure": blood_pressure_proxy,
            "activity_level": activity_level,
            "diet_quality": diet_quality,
            "sleep_hours": sleep_hours,
            "fatigue": fatigue,
            "smoking": smoking_proxy,
            "target": target,
            "source": "diabetes130us",
        }
    )
    return mapped


def map_heart_to_unified(raw_path: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_path, na_values="?")

    target = (df["target"].astype(float) > 0).astype(int)
    blood_pressure = df["trestbps"].astype(float)
    chol = df["chol"].astype(float)
    thalach = df["thalach"].astype(float)
    fbs = df["fbs"].astype(float)
    exang = df["exang"].astype(float)
    age = df["age"].astype(float)

    # UCI Cleveland does not include direct BMI/glucose/smoking, so use safe approximations.
    bmi_proxy = np.where(chol >= 280, 31.0, np.where(chol >= 220, 28.0, 25.0))
    glucose_proxy = np.where(fbs == 1, 130.0, 100.0)

    smoking_proxy = ((age >= 55.0) & (chol >= 240.0)).astype(float)

    mapped = pd.DataFrame(
        {
            "age": age,
            "bmi": bmi_proxy,
            "glucose": glucose_proxy,
            "blood_pressure": blood_pressure,
            "activity_level": (thalach / 200.0).clip(0.0, 1.0),
            "diet_quality": np.where(chol >= 280, 0.2, np.where(chol >= 220, 0.5, 0.8)),
            "sleep_hours": (7.4 - (0.004 * (age - 50.0))).clip(6.0, 8.0),
            "fatigue": exang.fillna(0.0),
            "smoking": smoking_proxy,
            "target": target,
            "source": "heart",
        }
    )
    return mapped


def map_heart_failure_to_unified(raw_path: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_path)

    age = pd.to_numeric(df["age"], errors="coerce").fillna(60.0)
    high_blood_pressure = pd.to_numeric(df["high_blood_pressure"], errors="coerce").fillna(0.0)
    diabetes = pd.to_numeric(df["diabetes"], errors="coerce").fillna(0.0)
    smoking = pd.to_numeric(df["smoking"], errors="coerce").fillna(0.0)
    ejection_fraction = pd.to_numeric(df["ejection_fraction"], errors="coerce").fillna(45.0)
    anaemia = pd.to_numeric(df["anaemia"], errors="coerce").fillna(0.0)
    serum_sodium = pd.to_numeric(df["serum_sodium"], errors="coerce").fillna(137.0)

    mapped = pd.DataFrame(
        {
            "age": age,
            "bmi": np.where(diabetes == 1.0, 29.5, 26.0) + np.where(age >= 65.0, 1.0, 0.0),
            "glucose": np.where(diabetes == 1.0, 148.0, 102.0),
            "blood_pressure": np.where(high_blood_pressure == 1.0, 145.0, 122.0),
            "activity_level": (ejection_fraction / 70.0).clip(0.05, 1.0),
            "diet_quality": np.where(serum_sodium < 135.0, 0.35, 0.6),
            "sleep_hours": np.where(anaemia == 1.0, 6.3, 7.0),
            "fatigue": np.where((anaemia == 1.0) | (ejection_fraction < 40.0), 1.0, 0.0),
            "smoking": smoking,
            "target": pd.to_numeric(df["death_event"], errors="coerce").fillna(0.0).astype(int),
            "source": "heart_failure",
        }
    )
    return mapped


def main() -> None:
    project_root = Path(__file__).resolve().parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    for spec in DATASETS.values():
        raw_path = raw_dir / spec["filename"]
        if not raw_path.exists():
            download_file(spec["openml_name"], spec["openml_version"], raw_path)

    metabolic_frames = [
        map_diabetes_to_unified(raw_dir / DATASETS["diabetes"]["filename"]),
        map_diabetes130us_to_unified(raw_dir / DATASETS["diabetes130us"]["filename"]),
    ]
    cardio_frames = [
        map_heart_to_unified(raw_dir / DATASETS["heart"]["filename"]),
        map_heart_failure_to_unified(raw_dir / DATASETS["heart_failure"]["filename"]),
    ]

    metabolic_df = pd.concat(metabolic_frames, ignore_index=True)
    cardio_df = pd.concat(cardio_frames, ignore_index=True)

    metabolic_df.to_csv(processed_dir / "metabolic_dataset.csv", index=False)
    cardio_df.to_csv(processed_dir / "cardio_dataset.csv", index=False)

    manifest = {
        "unified_features": UNIFIED_FEATURES,
        "raw_datasets": {name: spec["openml_name"] for name, spec in DATASETS.items()},
        "source_counts": {
            "metabolic": metabolic_df["source"].value_counts().to_dict(),
            "cardio": cardio_df["source"].value_counts().to_dict(),
        },
        "datasets": {
            "metabolic": str((processed_dir / "metabolic_dataset.csv").name),
            "cardio": str((processed_dir / "cardio_dataset.csv").name),
        },
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Saved:")
    print(f"- {processed_dir / 'metabolic_dataset.csv'}")
    print(f"- {processed_dir / 'cardio_dataset.csv'}")
    print(f"- {processed_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
