import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils import (
    load_raw, engineer_features, train_classification_model,
    INDUSTRY_BENCHMARKS, inject_theme
)

st.set_page_config(
    page_title="Employee Attrition Intelligence | Executive Overview",
    page_icon="📌",
    layout="wide",
)
inject_theme()

df = engineer_features(load_raw())

st.title("📌 Executive Overview — Employee Attrition Intelligence")
st.caption(
    "Single source of truth for People Managers & HR Leadership · "
    "Data refreshed from `data/EA.csv`"
)

# ---------------------------------------------------------------- filters --
with st.sidebar:
    st.header("🔎 Global Filters")
    dept_f = st.multiselect("Department", sorted(df["Department"].unique()))
    gender_f = st.multiselect("Gender", sorted(df["Gender"].unique()))
    jobrole_f = st.multiselect("Job Role", sorted(df["JobRole"].unique()))
    st.divider()
    st.markdown(
        "**Pages**\n\n"
        "1. Executive Overview (this page)\n"
        "2. Overall Data Analysis\n"
        "3. Classification Analysis\n"
        "4. Clustering Analysis\n"
        "5. Regression Analysis\n"
        "6. Deep Drill-Down\n"
        "7. Retention Playbook\n"
        "8. Persona Analysis\n"
        "9. Predictive Analysis\n"
        "10. Data Scope & Assumptions"
    )

fdf = df.copy()
if dept_f:
    fdf = fdf[fdf["Department"].isin(dept_f)]
if gender_f:
    fdf = fdf[fdf["Gender"].isin(gender_f)]
if jobrole_f:
    fdf = fdf[fdf["JobRole"].isin(jobrole_f)]

# ---------------------------------------------------------------- KPIs -----
total = len(fdf)
attr_rate = fdf["AttritionFlag"].mean() * 100
retention_rate = 100 - attr_rate
avg_income = fdf["MonthlyIncome"].mean()
overtime_share = (fdf["OverTime"] == "Yes").mean() * 100
avg_tenure = fdf["YearsAtCompany"].mean()
high_burnout_share = (fdf["BurnoutBand"] == "High").mean() * 100

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Headcount", f"{total:,}")
c2.metric("Attrition Rate", f"{attr_rate:.1f}%",
          delta=f"{attr_rate - INDUSTRY_BENCHMARKS['avg_attrition_rate']:.1f} pp vs benchmark",
          delta_color="inverse")
c3.metric("Retention Rate", f"{retention_rate:.1f}%")
c4.metric("Avg Monthly Income", f"${avg_income:,.0f}")
c5.metric("OverTime Workforce", f"{overtime_share:.1f}%")
c6.metric("High Burnout Risk", f"{high_burnout_share:.1f}%")

st.markdown("<div class='insight-box'>💡 <b>Headline insight:</b> "
            f"The company's current attrition rate is <b>{attr_rate:.1f}%</b>, "
            f"which is {'above' if attr_rate > INDUSTRY_BENCHMARKS['avg_attrition_rate'] else 'in line with or below'} "
            f"the typical corporate benchmark band (~{INDUSTRY_BENCHMARKS['avg_attrition_rate']:.0f}%). "
            "Explore the Classification and Retention Playbook pages for the specific levers driving this."
            "</div>", unsafe_allow_html=True)

st.divider()

# ------------------------------------------------------- top-row charts ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Attrition by Department")
    d = fdf.groupby("Department")["AttritionFlag"].mean().reset_index()
    d["AttritionFlag"] *= 100
    fig = px.bar(d, x="Department", y="AttritionFlag", text_auto=".1f",
                 color="AttritionFlag", color_continuous_scale="Oranges",
                 labels={"AttritionFlag": "Attrition Rate (%)"})
    fig.update_traces(texttemplate="%{y:.1f}%", textposition="outside")
    fig.update_layout(coloraxis_showscale=False, height=380)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Attrition by Job Role")
    d = fdf.groupby("JobRole")["AttritionFlag"].mean().reset_index()
    d["AttritionFlag"] *= 100
    d = d.sort_values("AttritionFlag", ascending=True)
    fig = px.bar(d, x="AttritionFlag", y="JobRole", orientation="h",
                 text_auto=".1f", color="AttritionFlag",
                 color_continuous_scale="Oranges",
                 labels={"AttritionFlag": "Attrition Rate (%)", "JobRole": ""})
    fig.update_traces(texttemplate="%{x:.1f}%", textposition="outside")
    fig.update_layout(coloraxis_showscale=False, height=380)
    st.plotly_chart(fig, use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    st.subheader("Retention vs Attrition — Overall Split")
    d = fdf["Attrition"].value_counts().rename({"No": "Stayed", "Yes": "Left"})
    fig = px.pie(values=d.values, names=d.index, hole=0.55,
                 color=d.index,
                 color_discrete_map={"Stayed": "#5B5FEF", "Left": "#E0764A"})
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

with col4:
    st.subheader("Complaint Risk Level (proxy: satisfaction composite)")
    d = fdf["ComplaintRiskLevel"].value_counts().reindex(["Red", "Yellow", "Green"])
    fig = go.Figure(go.Bar(
        x=d.index, y=d.values,
        marker_color=["#E0483C", "#E0B23C", "#4CAF7D"],
        text=[f"{v} ({v/total*100:.1f}%)" for v in d.values],
        textposition="outside"
    ))
    fig.update_layout(height=380, yaxis_title="Employees",
                       xaxis_title="Risk Level (🔴 Red = needs urgent attention)")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# --------------------------------------------------------- benchmark row --
st.subheader("📊 How the company compares to typical industry benchmarks")
bc1, bc2, bc3 = st.columns(3)
with bc1:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=attr_rate,
        delta={'reference': INDUSTRY_BENCHMARKS["avg_attrition_rate"]},
        title={"text": "Attrition Rate vs ~15% Benchmark"},
        gauge={"axis": {"range": [0, 40]},
               "bar": {"color": "#E0764A"},
               "steps": [{"range": [0, 15], "color": "#EAF6EC"},
                         {"range": [15, 40], "color": "#FFF1EA"}]}
    ))
    fig.update_layout(height=280)
    st.plotly_chart(fig, use_container_width=True)
with bc2:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=overtime_share,
        delta={'reference': INDUSTRY_BENCHMARKS["avg_overtime_share"]},
        title={"text": "OverTime Share vs ~25% Benchmark"},
        gauge={"axis": {"range": [0, 60]},
               "bar": {"color": "#5B5FEF"},
               "steps": [{"range": [0, 25], "color": "#EAF6EC"},
                         {"range": [25, 60], "color": "#EEF0FF"}]}
    ))
    fig.update_layout(height=280)
    st.plotly_chart(fig, use_container_width=True)
with bc3:
    avg_promo_gap = fdf["YearsSinceLastPromotion"].mean()
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=avg_promo_gap,
        delta={'reference': INDUSTRY_BENCHMARKS["avg_promotion_cycle_years"],
               "increasing": {"color": "#E0764A"}, "decreasing": {"color": "#4CAF7D"}},
        title={"text": "Avg Years Since Promotion vs ~3-yr Benchmark"},
        gauge={"axis": {"range": [0, 10]},
               "bar": {"color": "#4CAF7D"},
               "steps": [{"range": [0, 3], "color": "#FFF1EA"},
                         {"range": [3, 10], "color": "#EAF6EC"}]}
    ))
    fig.update_layout(height=280)
    st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Benchmark figures (~15% attrition, ~25% overtime prevalence, ~3-year promotion cycle) "
    "are widely-cited general corporate reference points, not a licensed third-party feed. "
    "Replace `INDUSTRY_BENCHMARKS` in `utils.py` with your own market/competitor data as it becomes available."
)

st.markdown(
    "<div class='limitation-box'>⚠️ <b>Data scope note:</b> This dataset is a single point-in-time HR "
    "extract (no exit-interview reasons, no multi-year performance trend, no employee-survey text, "
    "no customer data). Every page states clearly which figures are direct-from-data vs. a labelled "
    "proxy. See the <b>Data Scope &amp; Assumptions</b> page for the full breakdown against every "
    "question in your requirements document.</div>",
    unsafe_allow_html=True
)
