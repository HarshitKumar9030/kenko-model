# KenkoAI Model Training Pack

KenkoAI is a preventive health intelligence system. This package trains separate risk models using multiple domain datasets mapped into one unified feature schema.

## Unified Feature Schema

The whole pipeline maps every dataset to this schema first:

```python
[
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
```

## Included Datasets (downloaded automatically)

1. Diabetes (OpenML mirror of Pima Indians): metabolic signal
2. Diabetes 130-US Hospitals (OpenML): metabolic + care-pattern signal
3. Heart Disease (OpenML): cardiovascular signal
4. Heart Failure Clinical Records (OpenML): cardiovascular signal

## Model Training Strategy

- Unified schema mapping across all sources
- Separate heads for each risk type:
  - metabolic model
  - cardio model
- Automatic model selection per head using cross-validated ROC-AUC:
  - Logistic Regression
  - Random Forest
  - HistGradientBoosting
- Reliability diagnostics in training report:
  - dominant single-feature AUC checks
  - low-variance feature detection
  - suspicious performance caveat generation

## Folder Structure

```text
kenko-model/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── download_datasets.py
├── train_models.py
├── risk_engine.py
└── requirements.txt
```

## Local Run

```bash
pip install -r requirements.txt
python download_datasets.py
python train_models.py
python risk_engine.py
python -m streamlit run app.py
```

## Test Web App

The Streamlit app provides:

- Manual health input form
- Multi-risk output with overall risk band
- Prediction confidence score and confidence level
- Phenotype signature (risk pattern fingerprint)
- What-if intervention simulator with estimated improvement
- Suggested preventive actions and test recommendations
- Session trend tracking with CSV export

## Google Colab Run

If this folder is inside `/content/kenko-model`:

```python
%cd /content/kenko-model
!pip install -r requirements.txt
!python download_datasets.py
!python train_models.py
!python risk_engine.py
```

## Outputs

After training, you get:

- `models/metabolic_model.joblib`
- `models/cardio_model.joblib`
- `models/training_report.json`
- `data/processed/metabolic_dataset.csv`
- `data/processed/cardio_dataset.csv`

## Notes

- These outputs are risk probabilities, not diagnoses.
- Some features are not present in every dataset, so safe defaults or proxies are applied during schema mapping.
- The risk engine returns:
  - `metabolic_risk`
  - `cardio_risk`
  - `nutritional_deficiency_risk`
  - `overall_risk`
  - `risk_band`
  - `confidence_score`
  - `confidence_level`
  - `phenotype_signature`
  - `top_factors`
  - `recommended_actions`
  - `suggested_tests`
  - `intervention_simulation`
  - `insight_summary`
