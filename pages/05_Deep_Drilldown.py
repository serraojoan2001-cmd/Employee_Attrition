import streamlit as st
import pandas as pd
import plotly.express as px
from utils import load_raw, engineer_features, promotion_association, inject_theme

st.set_page_config(page_title="Deep Drill-Down", page_icon="🔎", layout="wide")

inject_theme()
st.title("🔎 Deep Drill-Down Analysis")
st.caption("Slice the workforce any way you need — cross-tabs, root-cause views, and free exploration.")

df = engineer_features(load_raw())

with st.sidebar:
    st.header("🔎 Drill-down Filters")
    dept_f = st.multiselect("Department", sorted(df["Department"].unique()))
    role_f = st.multiselect("Job Role", sorted(df["JobRole"].unique()))
    gender_f = st.multiselect("Gender", sorted(df["Gender"].unique()))
    marital_f = st.multiselect("Marital Status", sorted(df["MaritalStatus"].unique()))
    overtime_f = st.multiselect("OverTime", sorted(df["OverTime"].unique()))
    tenure_f = st.multiselect("Tenure Band", sorted(df["TenureGroup"].dropna().unique().astype(str)))

fdf = df.copy()
for col, sel in [("Department", dept_f), ("JobRole", role_f), ("Gender", gender_f),
                  ("MaritalStatus", marital_f), ("OverTime", overtime_f)]:
    if sel:
        fdf = fdf[fdf[col].isin(sel)]
if tenure_f:
    fdf = fdf[fdf["TenureGroup"].astype(str).isin(tenure_f)]

st.metric("Employees in current filter", len(fdf), f"{fdf['AttritionFlag'].mean()*100:.1f}% attrition rate")

st.divider()

# ------------------------------------------------------------- cross tab --
st.subheader("Custom Cross-Tab Explorer")
cat_cols = ["Department", "JobRole", "Gender", "MaritalStatus", "EducationField",
            "BusinessTravel", "OverTime", "AgeGroup", "TenureGroup", "IncomeBand",
            "DistanceBand", "BurnoutBand", "ComplaintRiskLevel", "RecentlyPromoted",
            "StockOptionLevel", "JobSatisfaction", "WorkLifeBalance"]
c1, c2 = st.columns(2)
with c1:
    dim_x = st.selectbox("Rows", cat_cols, index=0)
with c2:
    dim_y = st.selectbox("Columns", cat_cols, index=6)

pivot = pd.crosstab(fdf[dim_x], fdf[dim_y], values=fdf["AttritionFlag"], aggfunc="mean") * 100
fig = px.imshow(pivot.round(1), text_auto=".1f", color_continuous_scale="Oranges",
                 labels=dict(color="Attrition %"))
fig.update_layout(height=500, title=f"Attrition Rate (%): {dim_x} × {dim_y}")
st.plotly_chart(fig, use_container_width=True)

count_pivot = pd.crosstab(fdf[dim_x], fdf[dim_y])
with st.expander("Show underlying headcount for this cross-tab"):
    st.dataframe(count_pivot, use_container_width=True)

st.divider()

# ---------------------------------------------------- department root cause
st.subheader("Root-Cause View: Which Department Is Struggling Most?")
dept_stats = fdf.groupby("Department").agg(
    Employees=("EmployeeNumber", "count"),
    AttritionRate=("AttritionFlag", "mean"),
    AvgSatisfaction=("SatisfactionComposite", "mean"),
    AvgPerformance=("PerformanceRating", "mean"),
    OvertimeShare=("OverTime", lambda s: (s == "Yes").mean()),
).reset_index()
dept_stats["AttritionRate"] = (dept_stats["AttritionRate"] * 100).round(1)
dept_stats["OvertimeShare"] = (dept_stats["OvertimeShare"] * 100).round(1)
dept_stats["AvgSatisfaction"] = dept_stats["AvgSatisfaction"].round(2)
dept_stats["AvgPerformance"] = dept_stats["AvgPerformance"].round(2)
st.dataframe(dept_stats.sort_values("AttritionRate", ascending=False), use_container_width=True)

worst_dept = dept_stats.sort_values("AttritionRate", ascending=False).iloc[0]
st.markdown(
    f"<div style='background:#FFF1EA;border-left:4px solid #E0764A;color:#1A1A2E;padding:10px 14px;"
    f"border-radius:6px'>🚨 <b>{worst_dept['Department']}</b> has the highest attrition rate "
    f"({worst_dept['AttritionRate']}%), with an average satisfaction of "
    f"{worst_dept['AvgSatisfaction']}/4 and {worst_dept['OvertimeShare']}% of staff on OverTime.</div>",
    unsafe_allow_html=True
)

with st.expander("Boxplot: is there an outlier role driving this department's number?"):
    dept_pick = st.selectbox("Choose department to inspect", dept_stats["Department"])
    sub = fdf[fdf["Department"] == dept_pick]
    fig = px.box(sub, x="JobRole", y="MonthlyIncome", color="Attrition",
                 color_discrete_map={"No": "#5B5FEF", "Yes": "#E0764A"},
                 points="all")
    fig.update_layout(height=450, title=f"{dept_pick}: Income spread by Role & Attrition (points = individual employees, incl. outliers)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Every point is shown, including statistical outliers — nobody is dropped from the view. "
        "Hover a point to see whether an apparent outlier lines up with a short-tenure/low-training "
        "pattern (flagged elsewhere as a possible leave/onboarding case) before treating it as a "
        "performance or attrition signal."
    )

st.divider()

# --------------------------------------------------- promotion association
st.subheader("Promotion Drivers (Association-style Analysis)")
st.caption(
    "Which attributes correlate most with being promoted within the last 2 years? "
    "'Lift' > 1 means that group is promoted more often than the company baseline."
)
assoc, base = promotion_association(fdf)
st.metric("Company-wide 'promoted in last 2 years' rate", f"{base*100:.1f}%")
st.dataframe(assoc.head(20), use_container_width=True, height=400)
