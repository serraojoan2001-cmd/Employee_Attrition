import streamlit as st
import pandas as pd
import plotly.express as px
from utils import load_raw, engineer_features, train_clustering, inject_theme

st.set_page_config(page_title="Clustering Analysis", page_icon="🧩", layout="wide")

inject_theme()
st.title("🧩 Clustering Analysis — Employee Segments")
st.caption("K-Means groups employees with similar satisfaction, pay, tenure and commute patterns into natural segments.")

df = engineer_features(load_raw())

k = st.slider("Number of segments (K)", 2, 6, 4)
clustered, profile, km, scaler = train_clustering(df, k=k)

st.subheader("Segment Profiles")
disp = profile.rename(columns={
    "Segment": "Segment #", "Employees": "Employees",
    "AttritionRate": "Attrition Rate (%)", "AvgSatisfaction": "Avg Satisfaction (1-4)",
    "AvgIncome": "Avg Monthly Income", "AvgTenure": "Avg Tenure (yrs)",
    "AvgDistance": "Avg Commute (km)", "Label": "Segment Character"
})
disp["Avg Monthly Income"] = disp["Avg Monthly Income"].round(0)
disp["Avg Satisfaction (1-4)"] = disp["Avg Satisfaction (1-4)"].round(2)
disp["Avg Tenure (yrs)"] = disp["Avg Tenure (yrs)"].round(1)
disp["Avg Commute (km)"] = disp["Avg Commute (km)"].round(1)
st.dataframe(disp, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    fig = px.bar(profile, x="Segment", y="AttritionRate", color="Label",
                 text=profile["AttritionRate"].astype(str) + "%",
                 labels={"AttritionRate": "Attrition Rate (%)"})
    fig.update_layout(height=380, title="Attrition Rate by Segment")
    st.plotly_chart(fig, use_container_width=True)
with col2:
    fig = px.scatter(profile, x="AvgSatisfaction", y="AttritionRate",
                      size="Employees", color="Label", text="Segment",
                      labels={"AvgSatisfaction": "Avg Satisfaction",
                              "AttritionRate": "Attrition Rate (%)"})
    fig.update_traces(textposition="top center")
    fig.update_layout(height=380, title="Satisfaction vs Attrition (bubble = segment size)")
    st.plotly_chart(fig, use_container_width=True)

highest_risk = profile.sort_values("AttritionRate", ascending=False).iloc[0]
st.markdown(
    f"<div style='background:#FFF1EA;border-left:4px solid #E0764A;color:#1A1A2E;padding:10px 14px;"
    f"border-radius:6px'>🚨 <b>Priority segment:</b> Segment {int(highest_risk['Segment'])} "
    f"(\"{highest_risk['Label']}\") has the highest attrition rate at "
    f"<b>{highest_risk['AttritionRate']}%</b>, covering {int(highest_risk['Employees'])} employees. "
    "Cross-check this group on the Deep Drill-Down page to see which departments/roles it "
    "concentrates in.</div>", unsafe_allow_html=True
)

st.divider()

st.subheader("Explore a Segment")
seg_choice = st.selectbox("Segment", sorted(clustered["Segment"].unique()))
seg_df = clustered[clustered["Segment"] == seg_choice]
c1, c2, c3 = st.columns(3)
c1.metric("Employees in segment", len(seg_df))
c2.metric("Attrition rate", f"{seg_df['AttritionFlag'].mean()*100:.1f}%")
c3.metric("Avg income", f"${seg_df['MonthlyIncome'].mean():,.0f}")

c4, c5 = st.columns(2)
with c4:
    fig = px.pie(seg_df, names="Department", title="Department mix in this segment", hole=0.45)
    fig.update_layout(height=360)
    st.plotly_chart(fig, use_container_width=True)
with c5:
    fig = px.pie(seg_df, names="JobRole", title="Job Role mix in this segment", hole=0.45)
    fig.update_layout(height=360)
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ------------------------------------------------- complaint risk clusters
st.subheader("Complaint Risk Segmentation (Red / Yellow / Green)")
st.caption(
    "As requested in the requirements doc, this clusters employees into a Red/Yellow/Green "
    "triage system. This dataset has no live complaint-ticket feed, so the composite "
    "satisfaction score (Environment + Job + Relationship Satisfaction + Work-Life Balance) "
    "is used as the closest available proxy — swap in real complaint data if/when it's tracked."
)
complaint_summary = df.groupby("ComplaintRiskLevel", observed=True).agg(
    Employees=("EmployeeNumber", "count"),
    AttritionRate=("AttritionFlag", "mean")
).reset_index()
complaint_summary["AttritionRate"] = (complaint_summary["AttritionRate"] * 100).round(1)
complaint_summary["Share %"] = (complaint_summary["Employees"] / len(df) * 100).round(1)

fig = px.bar(complaint_summary, x="ComplaintRiskLevel", y="Employees",
             color="ComplaintRiskLevel",
             color_discrete_map={"Red": "#E0483C", "Yellow": "#E0B23C", "Green": "#4CAF7D"},
             text=complaint_summary["Share %"].astype(str) + "%",
             category_orders={"ComplaintRiskLevel": ["Red", "Yellow", "Green"]})
fig.update_layout(height=380)
st.plotly_chart(fig, use_container_width=True)
st.dataframe(complaint_summary, use_container_width=True)
