from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from risk_engine import predict_risks

APP_TITLE = "Kenko Risk Predictor"
APP_DESCRIPTION = "Enter lifestyle and health metrics below to generate early risk insights from the trained models."


def _ensure_session_state() -> None:
    if "history" not in st.session_state:
        st.session_state["history"] = []


def _collect_inputs() -> dict[str, Any]:
    st.header("Health Inputs")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", min_value=0, max_value=120, value=30)
        bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
        glucose = st.number_input("Glucose", min_value=50.0, max_value=300.0, value=100.0, step=1.0)
        glucose_context = st.selectbox("Glucose Sample Type", ["fasting", "random", "unknown"], index=0)
        blood_pressure = st.number_input(
            "Blood Pressure (systolic)",
            min_value=60.0,
            max_value=250.0,
            value=120.0,
            step=1.0,
        )
        fatigue = st.selectbox("Fatigue Level (0 = None, 1 = High)", [0.0, 0.5, 1.0])

    with col2:
        activity_level = st.selectbox(
            "Activity Level (0 = Sedentary, 1 = Very Active)",
            [0.0, 0.2, 0.5, 0.8, 1.0],
            index=2,
        )
        diet_quality = st.selectbox(
            "Diet Quality (0 = Poor, 1 = Excellent)",
            [0.0, 0.2, 0.5, 0.8, 1.0],
            index=2,
        )
        sleep_hours = st.number_input("Sleep Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.5)
        smoking = st.selectbox("Smoking (0 = No, 1 = Yes)", [0.0, 1.0])

    return {
        "age": age,
        "bmi": bmi,
        "glucose": glucose,
        "glucose_context": glucose_context,
        "blood_pressure": blood_pressure,
        "activity_level": activity_level,
        "diet_quality": diet_quality,
        "sleep_hours": sleep_hours,
        "fatigue": fatigue,
        "smoking": smoking,
    }


def _render_risk_overview(results: dict[str, Any]) -> None:
    m_risk = float(results.get("metabolic_risk", 0.0))
    c_risk = float(results.get("cardio_risk", 0.0))
    n_risk = float(results.get("nutritional_deficiency_risk", 0.0))
    overall = float(results.get("overall_risk", 0.0))

    col_res1, col_res2, col_res3 = st.columns(3)
    col_res1.metric("Metabolic Risk", f"{m_risk:.1%}", delta="High" if m_risk > 0.5 else "Normal", delta_color="inverse")
    col_res2.metric(
        "Estimated Cardio Risk",
        f"{c_risk:.1%}",
        delta="High" if c_risk > 0.5 else "Normal",
        delta_color="inverse",
    )
    col_res3.metric("Nutritional Risk", f"{n_risk:.1%}", delta="High" if n_risk > 0.4 else "Normal", delta_color="inverse")

    st.metric("Overall Risk", f"{overall:.1%}", delta=f"{str(results.get('risk_band', 'low')).title()} risk")
    st.progress(overall)


def _render_context_notes(results: dict[str, Any]) -> None:
    st.caption("Behavioral and lifestyle pattern estimate for early screening. Not a clinical diagnosis.")

    glucose_context_note = str(results.get("glucose_context_note", ""))
    if glucose_context_note:
        st.caption(glucose_context_note)

    cardio_calibration = dict(results.get("cardio_risk_calibration", {}))
    if cardio_calibration.get("age_scale_applied"):
        raw_cardio_risk = float(results.get("cardio_risk_raw", results.get("cardio_risk", 0.0)))
        cardio_risk = float(results.get("cardio_risk", 0.0))
        st.caption(
            f"Youth calibration applied to cardio estimate (raw {raw_cardio_risk:.1%} -> adjusted {cardio_risk:.1%})."
        )


def _render_model_meta(results: dict[str, Any]) -> None:
    confidence = float(results.get("confidence_score", 0.0))
    confidence_level = str(results.get("confidence_level", "low"))
    phenotype = str(results.get("phenotype_signature", "balanced_transition_profile"))
    reliability = dict(results.get("model_reliability", {}))

    col_meta1, col_meta2 = st.columns(2)
    col_meta1.metric("Prediction Confidence", f"{confidence:.1%}", delta=confidence_level.title())
    col_meta2.metric("Phenotype Signature", phenotype.replace("_", " ").title())

    if reliability.get("suspicious_performance", False):
        st.warning(reliability.get("caveat_message", "Structured-data performance may be optimistic."))
        st.caption(
            "Dominant features - "
            f"metabolic: {reliability.get('metabolic_dominant_feature', 'n/a')}, "
            f"cardio: {reliability.get('cardio_dominant_feature', 'n/a')}"
        )


def _render_factors_actions_tests(results: dict[str, Any]) -> None:
    factors = list(results.get("top_factors", []))
    recommendations = list(results.get("recommended_actions", []))
    suggested_tests = list(results.get("suggested_tests", []))

    st.markdown("### Top Risk Factors Detected")
    if factors:
        for factor in factors:
            st.warning(f"{str(factor).title()}")
    else:
        st.success("No major concerning factors detected from the inputs.")

    st.markdown("### Recommended Actions")
    if recommendations:
        for action in recommendations:
            st.write(f"- {action}")
    else:
        st.write("- Maintain current routine and monitor trends weekly.")

    st.markdown("### Suggested Preventive Tests")
    if suggested_tests:
        for test_name in suggested_tests:
            st.write(f"- {test_name}")
    else:
        st.write("- No immediate tests suggested based on this input snapshot.")


def _render_intervention_simulation(results: dict[str, Any]) -> None:
    simulations = list(results.get("intervention_simulation", []))
    st.markdown("### What-If Impact Simulator")

    sim_df = pd.DataFrame(simulations)
    if sim_df.empty:
        st.info("No intervention simulation available for this run.")
        return

    sim_df["estimated_overall_risk"] = sim_df["estimated_overall_risk"].map(lambda x: f"{float(x):.1%}")
    sim_df["estimated_improvement_pct"] = sim_df["estimated_improvement_pct"].map(lambda x: f"{float(x):.1f}%")
    st.dataframe(sim_df[["scenario", "description", "estimated_overall_risk", "estimated_improvement_pct"]], width="stretch")

    best = simulations[0]
    st.success(
        f"Best immediate lever: {str(best.get('scenario', '')).replace('_', ' ').title()} "
        f"(estimated improvement {float(best.get('estimated_improvement_pct', 0.0)):.1f}%)."
    )


def _append_history(results: dict[str, Any]) -> None:
    st.session_state["history"].append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "metabolic_risk": float(results.get("metabolic_risk", 0.0)),
            "cardio_risk": float(results.get("cardio_risk", 0.0)),
            "nutrition_risk": float(results.get("nutritional_deficiency_risk", 0.0)),
            "overall_risk": float(results.get("overall_risk", 0.0)),
        }
    )


def _render_history() -> None:
    history_df = pd.DataFrame(st.session_state["history"])
    if history_df.empty:
        return

    st.markdown("### Risk Trend (Current Session)")
    chart_df = history_df[["timestamp", "metabolic_risk", "cardio_risk", "nutrition_risk", "overall_risk"]].set_index(
        "timestamp"
    )
    st.line_chart(chart_df)
    st.dataframe(history_df, width="stretch")

    csv_data = history_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Session Trend CSV",
        data=csv_data,
        file_name="kenko_risk_history.csv",
        mime="text/csv",
        width="stretch",
    )


def _render_results(results: dict[str, Any]) -> None:
    st.subheader("Early Health Insights")
    st.info(str(results.get("insight_summary", "Risk summary unavailable.")))

    _render_risk_overview(results)
    _render_context_notes(results)
    _render_model_meta(results)
    _render_factors_actions_tests(results)
    _render_intervention_simulation(results)


def main() -> None:
    st.set_page_config(page_title="Kenko - Test App", page_icon="🏥", layout="centered")

    _ensure_session_state()

    st.title(APP_TITLE)
    st.markdown(APP_DESCRIPTION)

    payload = _collect_inputs()

    st.markdown("---")
    if not st.button("Predict Risks", type="primary", width="stretch"):
        return

    with st.spinner("Analyzing signals with trained models..."):
        try:
            results = predict_risks(payload)
            _render_results(results)
            _append_history(results)
            _render_history()
        except Exception as error:
            st.error(f"Error running prediction: {error}")


if __name__ == "__main__":
    main()
