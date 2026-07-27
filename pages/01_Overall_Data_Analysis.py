import streamlit as st
import pandas as pd
import plotly.express as px
from utils import load_raw, engineer_features, DEMOGRAPHIC_COLS, inject_theme

st.set_page_config(page_title="Overall Data Analysis", page_icon="📊", layout="wide")

inject_theme()
st.title("📊 Overall Data Analysis — Univariate & Bivariate")
st.caption("Every demographic and work-related column, viewed on its own and against Attrition.")

df = engineer_features(load_raw())

with st.sidebar:
    st.header("🔎 Filters")
    dept_f = st.multiselect("Department", sorted(df["Department"].unique()))
if dept_f:
    df = df[df["Department"].isin(dept_f)]

TOTAL = len(df)

# ---------------------------------------------------------------- helpers -
def univariate_categorical(col, title=None, top_n=None):
    d = df[col].value_counts(dropna=False).reset_index()
    d.columns = [col, "Count"]
    d["Percent"] = (d["Count"] / TOTAL * 100).round(1)
    if top_n:
        d = d.head(top_n)
    fig = px.bar(d, x=col, y="Count", text=d["Percent"].astype(str) + "%",
                 color="Count", color_continuous_scale="Blues")
    fig.update_layout(coloraxis_showscale=False, height=340,
                       title=title or f"Distribution of {col}")
    st.plotly_chart(fig, use_container_width=True)


def univariate_numeric(col, title=None, nbins=25):
    fig = px.histogram(df, x=col, nbins=nbins, color_discrete_sequence=["#5B5FEF"])
    fig.update_layout(height=340, title=title or f"Distribution of {col}",
                       yaxis_title="Employees")
    st.plotly_chart(fig, use_container_width=True)
    s = df[col]
    st.caption(f"Mean {s.mean():.1f} · Median {s.median():.1f} · "
               f"Std {s.std():.1f} · Min {s.min()} · Max {s.max()}")


def bivariate_attrition_categorical(col, title=None):
    d = df.groupby(col)["AttritionFlag"].agg(["mean", "count"]).reset_index()
    d["mean"] *= 100
    d = d.sort_values("mean", ascending=False)
    fig = px.bar(d, x=col, y="mean", text=d["mean"].round(1).astype(str) + "%",
                 color="mean", color_continuous_scale="Oranges",
                 labels={"mean": "Attrition Rate (%)"})
    fig.update_layout(coloraxis_showscale=False, height=340,
                       title=title or f"Attrition Rate by {col}")
    st.plotly_chart(fig, use_container_width=True)


tabs = st.tabs(["👤 Demographics", "💼 Work Profile", "😊 Satisfaction & Wellbeing",
                 "💰 Compensation", "🎓 Career & Growth"])

# ------------------------------------------------------------ demographics
with tabs[0]:
    st.markdown("### Demographic Univariate Analysis")
    c1, c2 = st.columns(2)
    with c1:
        univariate_numeric("Age", "Age Distribution")
    with c2:
        univariate_categorical("Gender", "Gender Split")

    c3, c4 = st.columns(2)
    with c3:
        univariate_categorical("MaritalStatus", "Marital Status Split")
    with c4:
        univariate_categorical("Education", "Education Level (1=Below College .. 5=Doctor)")

    c5, c6 = st.columns(2)
    with c5:
        univariate_categorical("EducationField", "Education Field")
    with c6:
        univariate_numeric("DistanceFromHome", "Distance From Home (km)")

    st.divider()
    st.markdown("### Demographics vs Attrition")
    c7, c8 = st.columns(2)
    with c7:
        bivariate_attrition_categorical("Gender")
    with c8:
        bivariate_attrition_categorical("MaritalStatus")

    c9, c10 = st.columns(2)
    with c9:
        bivariate_attrition_categorical("AgeGroup", "Attrition Rate by Age Group")
    with c10:
        bivariate_attrition_categorical("DistanceBand", "Attrition Rate by Commute Distance")

    st.markdown(
        "<div style='background:#EEF0FF;border-left:4px solid #5B5FEF;color:#1A1A2E;padding:10px 14px;"
        "border-radius:6px'>💡 <b>Insight:</b> Compare the Gender split above against the "
        "Gender attrition-rate chart — if attrition is fairly balanced across genders, that's "
        "reassuring, but always sanity-check any single-digit gender gap against small sample "
        "sizes before drawing conclusions, and never treat a life event (parental leave, "
        "sabbatical) captured elsewhere as an attrition cause in itself.</div>",
        unsafe_allow_html=True
    )

# ------------------------------------------------------------ work profile
with tabs[1]:
    st.markdown("### Work Profile Univariate Analysis")
    c1, c2 = st.columns(2)
    with c1:
        univariate_categorical("Department", "Department Split")
    with c2:
        univariate_categorical("JobRole", "Job Role Split")

    c3, c4 = st.columns(2)
    with c3:
        univariate_categorical("BusinessTravel", "Business Travel Frequency")
    with c4:
        univariate_categorical("OverTime", "OverTime Split")

    c5, c6 = st.columns(2)
    with c5:
        univariate_categorical("JobLevel", "Job Level")
    with c6:
        univariate_numeric("NumCompaniesWorked", "Number of Companies Worked Previously")

    st.divider()
    st.markdown("### Work Profile vs Attrition")
    c7, c8 = st.columns(2)
    with c7:
        bivariate_attrition_categorical("Department")
    with c8:
        bivariate_attrition_categorical("BusinessTravel")

    c9, c10 = st.columns(2)
    with c9:
        bivariate_attrition_categorical("OverTime")
    with c10:
        bivariate_attrition_categorical("JobRole")

# ------------------------------------------------------ satisfaction/wellbeing
with tabs[2]:
    st.markdown("### Satisfaction & Wellbeing Univariate Analysis")
    c1, c2 = st.columns(2)
    with c1:
        univariate_categorical("JobSatisfaction", "Job Satisfaction (1=Low .. 4=Very High)")
    with c2:
        univariate_categorical("EnvironmentSatisfaction", "Environment Satisfaction")

    c3, c4 = st.columns(2)
    with c3:
        univariate_categorical("WorkLifeBalance", "Work-Life Balance")
    with c4:
        univariate_categorical("RelationshipSatisfaction", "Relationship Satisfaction")

    c5, c6 = st.columns(2)
    with c5:
        univariate_categorical("BurnoutBand", "Burnout Risk Band (modelled proxy)")
    with c6:
        univariate_categorical("ComplaintRiskLevel", "Complaint Risk Level (modelled proxy)")

    st.divider()
    st.markdown("### Wellbeing vs Attrition")
    c7, c8 = st.columns(2)
    with c7:
        bivariate_attrition_categorical("WorkLifeBalance")
    with c8:
        bivariate_attrition_categorical("BurnoutBand", "Attrition Rate by Burnout Band")

    burned_pct = (df["BurnoutBand"] == "High").mean() * 100
    st.markdown(
        f"<div style='background:#EEF0FF;border-left:4px solid #5B5FEF;color:#1A1A2E;padding:10px 14px;"
        f"border-radius:6px'>💡 <b>Insight:</b> <b>{burned_pct:.1f}%</b> of employees fall into "
        "the High Burnout Risk band (OverTime=Yes, low Work-Life Balance, low Job Satisfaction). "
        "This is our best data-driven proxy for 'percentage of employees feeling burned out today' "
        "since the dataset has no direct survey question for it.</div>",
        unsafe_allow_html=True
    )

# ------------------------------------------------------------ compensation
with tabs[3]:
    st.markdown("### Compensation Univariate Analysis")
    c1, c2 = st.columns(2)
    with c1:
        univariate_numeric("MonthlyIncome", "Monthly Income Distribution")
    with c2:
        univariate_numeric("PercentSalaryHike", "Percent Salary Hike Distribution")

    c3, c4 = st.columns(2)
    with c3:
        univariate_categorical("StockOptionLevel", "Stock Option Level")
    with c4:
        univariate_categorical("IncomeBand", "Income Band (Quartiles)")

    st.divider()
    st.markdown("### Compensation vs Attrition")
    c5, c6 = st.columns(2)
    with c5:
        bivariate_attrition_categorical("IncomeBand", "Attrition Rate by Income Quartile")
    with c6:
        bivariate_attrition_categorical("StockOptionLevel", "Attrition Rate by Stock Option Level")

# ------------------------------------------------------------ career/growth
with tabs[4]:
    st.markdown("### Career & Growth Univariate Analysis")
    c1, c2 = st.columns(2)
    with c1:
        univariate_numeric("YearsAtCompany", "Years At Company")
    with c2:
        univariate_numeric("YearsSinceLastPromotion", "Years Since Last Promotion")

    c3, c4 = st.columns(2)
    with c3:
        univariate_numeric("TrainingTimesLastYear", "Training Sessions Last Year")
    with c4:
        univariate_categorical("PerformanceRating", "Performance Rating (3=Excellent, 4=Outstanding)")

    st.divider()
    st.markdown("### Career & Growth vs Attrition")
    c5, c6 = st.columns(2)
    with c5:
        bivariate_attrition_categorical("TenureGroup", "Attrition Rate by Tenure Band")
    with c6:
        bivariate_attrition_categorical("RecentlyPromoted", "Attrition Rate — Recently Promoted vs Not")
