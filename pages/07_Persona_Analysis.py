import streamlit as st
import pandas as pd
import plotly.express as px
from utils import load_raw, engineer_features, build_personas, inject_theme

st.set_page_config(page_title="Persona Analysis", page_icon="🎭", layout="wide")
inject_theme()
st.title("🎭 Persona Analysis — Who Are Your Employees, Really?")
st.caption(
    "Rule-based personas built from the same signals used across this dashboard "
    "(overtime, pay, promotion gap, tenure, commute) — each employee is assigned to exactly "
    "one persona, so headcounts always sum to the total workforce."
)

df = engineer_features(load_raw())
personas_df, summary = build_personas(df)

st.subheader("Persona Overview")
c1, c2 = st.columns([1.3, 1])
with c1:
    fig = px.bar(summary, x="Persona", y="AttritionRate",
                 text=summary["AttritionRate"].astype(str) + "%",
                 color="AttritionRate", color_continuous_scale="Oranges",
                 labels={"AttritionRate": "Attrition Rate (%)"})
    fig.update_layout(height=430, coloraxis_showscale=False, xaxis_tickangle=-25,
                       plot_bgcolor="white", paper_bgcolor="white", font_color="#1A1A2E")
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)
with c2:
    fig = px.pie(summary, names="Persona", values="Employees", hole=0.45)
    fig.update_traces(textinfo="percent")
    fig.update_layout(height=430, showlegend=True,
                       plot_bgcolor="white", paper_bgcolor="white", font_color="#1A1A2E")
    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Persona Cards")
cols_per_row = 2
personas_list = summary.to_dict("records")
for i in range(0, len(personas_list), cols_per_row):
    row_personas = personas_list[i:i + cols_per_row]
    cols = st.columns(cols_per_row)
    for col, p in zip(cols, row_personas):
        risk_color = "#E0764A" if p["AttritionRate"] > df["AttritionFlag"].mean() * 100 else "#4CAF7D"
        with col:
            st.markdown(
                f"""
                <div style='border:1px solid #E1E3EC;border-radius:12px;padding:16px 18px;
                margin-bottom:14px;background:#FAFAFC'>
                    <h4 style='margin:0 0 6px 0'>{p['Persona']}</h4>
                    <p style='color:#4A4A5A;font-size:0.9rem;margin-bottom:10px'>{p['Description']}</p>
                    <div style='display:flex;gap:18px;flex-wrap:wrap;margin-bottom:10px'>
                        <div><b>{p['Employees']}</b><br><span style='font-size:0.78rem;color:#4A4A5A'>Employees ({p['Share %']}%)</span></div>
                        <div><b style='color:{risk_color}'>{p['AttritionRate']}%</b><br><span style='font-size:0.78rem;color:#4A4A5A'>Attrition Rate</span></div>
                        <div><b>${p['AvgIncome']:,.0f}</b><br><span style='font-size:0.78rem;color:#4A4A5A'>Avg Income</span></div>
                        <div><b>{p['AvgSatisfaction']}/4</b><br><span style='font-size:0.78rem;color:#4A4A5A'>Avg Satisfaction</span></div>
                        <div><b>{p['AvgTenure']} yrs</b><br><span style='font-size:0.78rem;color:#4A4A5A'>Avg Tenure</span></div>
                    </div>
                    <div style='background:#EEF0FF;border-radius:6px;padding:8px 10px;font-size:0.85rem'>
                        🎯 <b>Recommended action:</b> {p['Action']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

st.divider()

st.subheader("Explore a Persona")
persona_choice = st.selectbox("Choose a persona", summary["Persona"])
sub = personas_df[personas_df["Persona"] == persona_choice]
c3, c4, c5 = st.columns(3)
c3.metric("Employees", len(sub))
c4.metric("Attrition rate", f"{sub['AttritionFlag'].mean()*100:.1f}%")
c5.metric("Avg income", f"${sub['MonthlyIncome'].mean():,.0f}")

c6, c7 = st.columns(2)
with c6:
    fig = px.pie(sub, names="Department", title="Department mix", hole=0.45)
    fig.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white", font_color="#1A1A2E")
    st.plotly_chart(fig, use_container_width=True)
with c7:
    fig = px.pie(sub, names="JobRole", title="Job Role mix", hole=0.45)
    fig.update_layout(height=350, plot_bgcolor="white", paper_bgcolor="white", font_color="#1A1A2E")
    st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    sub[["EmployeeNumber", "Department", "JobRole", "MonthlyIncome", "YearsAtCompany",
         "JobSatisfaction", "WorkLifeBalance", "Attrition"]].reset_index(drop=True),
    use_container_width=True, height=300
)
