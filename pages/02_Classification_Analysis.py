import streamlit as st
import pandas as pd
import plotly.express as px
from utils import (
    inject_theme,
    load_raw, engineer_features, train_classification_model,
    top_risk_drivers_for_employee, build_diverging_pct_chart,
    build_small_multiples_comparison
)

st.set_page_config(page_title="Classification Analysis", page_icon="🤖", layout="wide")

inject_theme()
st.title("🤖 Classification Analysis — Who Is Likely to Leave?")
st.caption(
    "A Random Forest classifier trained on work-related factors predicts each employee's "
    "attrition risk, so people managers can act *before* someone resigns."
)

df = engineer_features(load_raw())
model, metrics, importances, scored, encoders = train_classification_model(df)

st.markdown(
    "<div style='background:#EEF0FF;border-left:4px solid #5B5FEF;color:#1A1A2E;padding:10px 14px;"
    "border-radius:6px;font-size:0.9rem'>⚖️ <b>Fairness note:</b> Gender, Marital Status and "
    "Age are intentionally <b>excluded</b> from the model's input features. The model only "
    "learns from actionable, work-related signals (overtime, satisfaction, pay, tenure, "
    "commute, role) so it can never flag someone as a flight-risk because of a protected "
    "characteristic — e.g. a woman returning from parental leave.</div>",
    unsafe_allow_html=True
)
st.write("")

# --------------------------------------------------------------- metrics --
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
m2.metric("Precision", f"{metrics['precision']*100:.1f}%")
m3.metric("Recall", f"{metrics['recall']*100:.1f}%")
m4.metric("F1 Score", f"{metrics['f1']*100:.1f}%")
m5.metric("ROC-AUC", f"{metrics['roc_auc']:.2f}")
st.caption(
    "Recall matters most here: it's more costly to miss a real flight-risk than to "
    "double-check someone who turns out to be fine. Metrics are on a held-out 25% test split."
)

st.divider()

col1, col2 = st.columns([1.2, 1])
with col1:
    st.subheader("What drives the model's predictions?")
    top_imp = importances.head(12).reset_index()
    top_imp.columns = ["Feature", "Importance"]
    fig = px.bar(top_imp.sort_values("Importance"), x="Importance", y="Feature",
                 orientation="h", color="Importance", color_continuous_scale="Purples")
    fig.update_layout(coloraxis_showscale=False, height=440)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Risk distribution — active employees")
    active = scored[scored["Attrition"] == "No"]
    fig = px.histogram(active, x="AttritionRiskProb", nbins=25,
                        color_discrete_sequence=["#E0764A"])
    fig.update_layout(height=440, xaxis_title="Predicted probability of leaving",
                       yaxis_title="Active employees")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# --------------------------------------------------------- risk watchlist -
st.subheader("🚨 Early-Warning Watchlist — Currently Active, High Predicted Risk")
active = scored[scored["Attrition"] == "No"].copy()
threshold = st.slider("Risk probability threshold", 0.1, 0.9, 0.4, 0.05)
watch = active[active["AttritionRiskProb"] >= threshold].sort_values(
    "AttritionRiskProb", ascending=False
)
pct_at_risk = len(watch) / len(active) * 100
st.markdown(
    f"<div style='background:#FFF1EA;border-left:4px solid #E0764A;color:#1A1A2E;padding:10px 14px;"
    f"border-radius:6px'>📌 <b>{len(watch)} employees ({pct_at_risk:.1f}% of the current "
    "active workforce)</b> are predicted at or above this risk threshold — this is our "
    "modelled answer to 'percentage of employees planning to leave in the next year'.</div>",
    unsafe_allow_html=True
)

df_means = df[df.select_dtypes("number").columns].mean()
watch_display = watch.copy()
watch_display["TopRiskFactors"] = watch_display.apply(
    lambda r: ", ".join(top_risk_drivers_for_employee(r, importances, df_means)) or "Mixed factors",
    axis=1
)
show_cols = ["EmployeeNumber", "Department", "JobRole", "MonthlyIncome",
             "OverTime", "YearsAtCompany", "JobSatisfaction",
             "AttritionRiskProb", "TopRiskFactors", "PossibleLeavePattern"]
watch_display["AttritionRiskProb"] = (watch_display["AttritionRiskProb"] * 100).round(1)
st.dataframe(
    watch_display[show_cols].rename(columns={
        "AttritionRiskProb": "Risk %", "PossibleLeavePattern": "Check: possible leave/onboarding pattern?"
    }).head(200),
    use_container_width=True, height=380
)
st.caption(
    "⚠️ Before acting on this list, managers should confirm the 'possible leave/onboarding "
    "pattern' column is False for the employee — the model has no visibility into approved "
    "leave (parental, medical, sabbatical) and a low-tenure, low-training-hours pattern can "
    "sometimes reflect that rather than disengagement."
)

st.divider()

# ---------------------------------------------------------- stayers vs leavers
st.subheader("Stayers vs Leavers — Key Differentiators")
st.caption(
    "Raw values here span very different scales (income in thousands vs. a 1-4 satisfaction "
    "score), so we show a normalized % difference first, then the actual values per factor "
    "below — each on its own scale so nothing gets visually drowned out."
)
factor_labels = {
    "MonthlyIncome": "Monthly Income", "JobSatisfaction": "Job Satisfaction",
    "WorkLifeBalance": "Work-Life Balance", "YearsAtCompany": "Years At Company",
    "DistanceFromHome": "Distance From Home", "YearsSinceLastPromotion": "Years Since Promotion",
}
higher_is_risk = {
    "MonthlyIncome": False, "JobSatisfaction": False, "WorkLifeBalance": False,
    "YearsAtCompany": False, "DistanceFromHome": True, "YearsSinceLastPromotion": True,
}
st.plotly_chart(build_diverging_pct_chart(df, factor_labels, higher_is_risk),
                 use_container_width=True)
with st.expander("See actual average values per factor (each own scale)"):
    st.plotly_chart(build_small_multiples_comparison(df, factor_labels), use_container_width=True)
