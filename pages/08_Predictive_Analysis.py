import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from utils import (
    load_raw, engineer_features, train_classification_model, inject_theme,
    get_feature_defaults, predict_single_employee, forecast_attrition,
    estimate_attrition_cost, top_risk_drivers_for_employee
)

st.set_page_config(page_title="Predictive Analysis", page_icon="🔮", layout="wide")
inject_theme()
st.title("🔮 Predictive Analysis")
st.caption(
    "Forward-looking tools built on the Classification model: score any individual, "
    "project the next 12 months if current conditions persist, and estimate the financial "
    "impact of attrition."
)

df = engineer_features(load_raw())
model, metrics, importances, scored, encoders = train_classification_model(df)
defaults = get_feature_defaults(df)

tab1, tab2, tab3 = st.tabs(["👤 Individual Predictor", "📅 12-Month Forecast", "💵 Cost of Attrition"])

# =========================================================== INDIVIDUAL ===
with tab1:
    st.subheader("Score a Real or Hypothetical Employee")
    st.caption("Adjust the key levers below — every other factor is held at the company median/mode.")

    c1, c2, c3 = st.columns(3)
    with c1:
        overtime = st.selectbox("OverTime", sorted(df["OverTime"].unique()))
        department = st.selectbox("Department", sorted(df["Department"].unique()))
        jobrole = st.selectbox("Job Role", sorted(df["JobRole"].unique()))
        business_travel = st.selectbox("Business Travel", sorted(df["BusinessTravel"].unique()))
    with c2:
        income = st.slider("Monthly Income ($)", int(df["MonthlyIncome"].min()),
                            int(df["MonthlyIncome"].max()), int(df["MonthlyIncome"].median()), step=100)
        distance = st.slider("Distance From Home (km)", 0, 30, int(df["DistanceFromHome"].median()))
        years_at_company = st.slider("Years At Company", 0, 40, int(df["YearsAtCompany"].median()))
        years_since_promo = st.slider("Years Since Last Promotion", 0, 15, int(df["YearsSinceLastPromotion"].median()))
    with c3:
        job_satisfaction = st.select_slider("Job Satisfaction", [1, 2, 3, 4], value=3)
        work_life_balance = st.select_slider("Work-Life Balance", [1, 2, 3, 4], value=3)
        stock_option = st.select_slider("Stock Option Level", [0, 1, 2, 3], value=1)
        num_companies = st.slider("Prior Companies Worked", 0, 10, int(df["NumCompaniesWorked"].median()))

    input_dict = dict(defaults)
    input_dict.update({
        "OverTime": overtime, "Department": department, "JobRole": jobrole,
        "BusinessTravel": business_travel, "MonthlyIncome": income,
        "DistanceFromHome": distance, "YearsAtCompany": years_at_company,
        "YearsSinceLastPromotion": years_since_promo, "JobSatisfaction": job_satisfaction,
        "WorkLifeBalance": work_life_balance, "StockOptionLevel": stock_option,
        "NumCompaniesWorked": num_companies,
    })

    risk = predict_single_employee(model, encoders, input_dict) * 100

    st.divider()
    r1, r2 = st.columns([1, 1.4])
    with r1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk,
            title={"text": "Predicted Attrition Risk"},
            number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]},
                   "bar": {"color": "#E0764A" if risk >= 40 else "#4CAF7D"},
                   "steps": [{"range": [0, 40], "color": "#EAF6EC"},
                             {"range": [40, 100], "color": "#FFF1EA"}]}
        ))
        fig.update_layout(height=300, paper_bgcolor="white", font_color="#1A1A2E")
        st.plotly_chart(fig, use_container_width=True)
    with r2:
        if risk >= 60:
            st.error(f"🔴 High risk ({risk:.1f}%) — recommend a proactive 1:1 conversation this week.")
        elif risk >= 35:
            st.warning(f"🟡 Moderate risk ({risk:.1f}%) — monitor and address the flagged factors below.")
        else:
            st.success(f"🟢 Low risk ({risk:.1f}%) — no urgent action indicated.")

        df_means = df[df.select_dtypes("number").columns].mean()
        drivers = top_risk_drivers_for_employee(pd.Series(input_dict), importances, df_means, top_n=4)
        if drivers:
            st.markdown("**Top factors pushing risk up for this profile:**")
            for d in drivers:
                st.markdown(f"- {d}")
        else:
            st.markdown("No single factor stands out — this profile looks broadly typical.")

# ============================================================ FORECAST ====
with tab2:
    st.subheader("12-Month Attrition Forecast")
    st.caption(
        "Projects today's overall attrition rate forward as a monthly hazard rate, assuming "
        "current conditions persist. This is a planning estimate, not a guarantee — use it to "
        "size retention investment, not as a precise prediction."
    )
    months = st.slider("Forecast horizon (months)", 3, 24, 12)
    forecast_df, annual_rate, monthly_rate = forecast_attrition(df, months=months)

    c1, c2, c3 = st.columns(3)
    c1.metric("Current annual attrition rate", f"{annual_rate*100:.1f}%")
    c2.metric("Implied monthly rate", f"{monthly_rate*100:.2f}%")
    c3.metric(f"Expected leavers over {months} months",
              f"{forecast_df['CumulativeExpectedLeavers'].iloc[-1]:.0f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast_df["Month"], y=forecast_df["CumulativeExpectedLeavers"],
                              mode="lines+markers", name="Cumulative expected leavers",
                              line=dict(color="#E0764A", width=3)))
    fig.update_layout(height=400, xaxis_title="Month", yaxis_title="Expected cumulative leavers",
                       plot_bgcolor="white", paper_bgcolor="white", font_color="#1A1A2E")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Department-level extrapolation** (each department's own historical rate, same method)")
    dept_forecasts = []
    for dept in sorted(df["Department"].unique()):
        sub = df[df["Department"] == dept]
        f_df, a_rate, m_rate = forecast_attrition(sub, months=months)
        dept_forecasts.append({
            "Department": dept, "Headcount": len(sub),
            "Current Attrition Rate": f"{a_rate*100:.1f}%",
            f"Expected Leavers ({months} mo)": f"{f_df['CumulativeExpectedLeavers'].iloc[-1]:.1f}"
        })
    st.dataframe(pd.DataFrame(dept_forecasts), use_container_width=True)

# ========================================================= COST ESTIMATE ==
with tab3:
    st.subheader("Estimated Financial Impact of Attrition")
    st.caption(
        "Rule-of-thumb: replacement cost per departure ≈ a multiple of that role's annual "
        "salary (recruiting, lost productivity, onboarding/training ramp-up). The commonly "
        "cited industry range is roughly 0.5x-2x annual salary — adjust the slider to match "
        "your own HR finance assumptions."
    )
    multiple = st.slider("Replacement cost multiple (× annual salary)", 0.5, 2.0, 1.0, 0.1)
    horizon = st.slider("Time horizon for this estimate (months)", 3, 24, 12, key="cost_horizon")
    forecast_df2, _, _ = forecast_attrition(df, months=horizon)
    est_cost, expected_leavers, avg_salary = estimate_attrition_cost(
        df, forecast_df2, replacement_cost_multiple=multiple
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Avg annual salary", f"${avg_salary:,.0f}")
    c2.metric(f"Expected leavers ({horizon} mo)", f"{expected_leavers:.0f}")
    c3.metric("Estimated total cost", f"${est_cost:,.0f}")

    st.markdown(
        "<div style='background:#FFF1EA;border-left:4px solid #E0764A;color:#1A1A2E;"
        "padding:12px 16px;border-radius:6px'>💰 <b>Why this matters:</b> Even a modest "
        "reduction in attrition — say, 2 fewer departures over this period — is worth "
        f"roughly <b>${2*avg_salary*multiple:,.0f}</b> at this multiple. That's the budget "
        "ceiling worth spending on the retention levers in the Retention Playbook page.</div>",
        unsafe_allow_html=True
    )
