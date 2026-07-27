import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from utils import load_raw, engineer_features, train_regression_model, inject_theme

st.set_page_config(page_title="Regression Analysis", page_icon="📈", layout="wide")

inject_theme()
st.title("📈 Regression Analysis — What Explains Pay & Risk Levels?")
st.caption(
    "Regression models quantify how much each factor moves a continuous outcome — useful for "
    "pay-equity checks and for turning attrition risk into a smooth 0-100 score."
)

df = engineer_features(load_raw())

target = st.selectbox(
    "Target variable to explain",
    ["MonthlyIncome", "YearsSinceLastPromotion", "PercentSalaryHike"],
    help="MonthlyIncome is the most useful for pay-equity and compensation-driver analysis."
)

model, metrics, importances, lin_metrics, X_test, y_test, pred = train_regression_model(df, target=target)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Random Forest R²", f"{metrics['r2']:.3f}")
m2.metric("Random Forest MAE", f"{metrics['mae']:,.0f}")
m3.metric("Linear Regression R²", f"{lin_metrics['r2']:.3f}")
m4.metric("Linear Regression MAE", f"{lin_metrics['mae']:,.0f}")
st.caption(
    "R² closer to 1 = the model explains most of the variation. We show both a flexible "
    "Random Forest and a plain Linear Regression so you can sanity-check whether the "
    "relationship is roughly linear or more complex."
)

col1, col2 = st.columns(2)
with col1:
    st.subheader(f"What drives {target}?")
    top_imp = importances.head(10).reset_index()
    top_imp.columns = ["Feature", "Importance"]
    fig = px.bar(top_imp.sort_values("Importance"), x="Importance", y="Feature",
                 orientation="h", color="Importance", color_continuous_scale="Teal")
    fig.update_layout(coloraxis_showscale=False, height=420)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Predicted vs Actual")
    comp = pd.DataFrame({"Actual": y_test, "Predicted": pred})
    fig = px.scatter(comp, x="Actual", y="Predicted", opacity=0.5,
                      color_discrete_sequence=["#5B5FEF"])
    lims = [comp.min().min(), comp.max().max()]
    fig.add_shape(type="line", x0=lims[0], y0=lims[0], x1=lims[1], y1=lims[1],
                  line=dict(color="#E0764A", dash="dash"))
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

st.divider()

if target == "MonthlyIncome":
    st.subheader("Pay Equity Check: Actual vs Model-Expected Income")
    st.caption(
        "Comparing what an employee actually earns against what the model — trained on "
        "experience, level, role and performance only — expects them to earn. Large negative "
        "gaps are worth a compensation review."
    )
    # Recompute predictions across the whole dataset using the same encoding as training
    from sklearn.preprocessing import LabelEncoder
    from utils import REGRESSION_FEATURES
    Xall = df[REGRESSION_FEATURES].copy()
    for c in Xall.select_dtypes(include="object").columns:
        Xall[c] = LabelEncoder().fit_transform(Xall[c])
    df["ExpectedIncome"] = model.predict(Xall)
    df["IncomeGap"] = df["MonthlyIncome"] - df["ExpectedIncome"]

    gap_by_gender = df.groupby("Gender")["IncomeGap"].mean().reset_index()
    fig = px.bar(gap_by_gender, x="Gender", y="IncomeGap",
                 title="Avg Income Gap (Actual - Expected) by Gender",
                 color="IncomeGap", color_continuous_scale="RdBu", color_continuous_midpoint=0)
    fig.update_layout(height=360, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    biggest_underpaid = df.sort_values("IncomeGap").head(15)[
        ["EmployeeNumber", "Department", "JobRole", "JobLevel",
         "MonthlyIncome", "ExpectedIncome", "IncomeGap", "Attrition"]
    ]
    st.markdown("**Top 15 largest negative pay gaps (potential under-compensation risk)**")
    st.dataframe(biggest_underpaid, use_container_width=True, height=350)

st.divider()
st.subheader("Attrition Risk as a Continuous Score")
st.caption(
    "Instead of a binary Yes/No, turning attrition into a 0-100 risk score lets managers "
    "triage rather than just flag. This reuses the classification model's predicted "
    "probability, scaled to a percentage — see the Classification Analysis page for the "
    "full model and watchlist."
)
