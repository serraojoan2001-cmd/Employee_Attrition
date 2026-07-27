import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils import (
    load_raw, engineer_features, train_classification_model, inject_theme,
    build_diverging_pct_chart, build_small_multiples_comparison
)

st.set_page_config(page_title="Retention Playbook", page_icon="🧭", layout="wide")

inject_theme()
st.title("🧭 Retention Playbook — Why People Stay, Why People Leave, What To Do")

df = engineer_features(load_raw())
model, metrics, importances, scored, encoders = train_classification_model(df)

# ------------------------------------------------------- stay vs leave ----
st.subheader("Why People Stay vs Why People Leave")
factors = {
    "MonthlyIncome": "Monthly Income ($)",
    "JobSatisfaction": "Job Satisfaction (1-4)",
    "EnvironmentSatisfaction": "Environment Satisfaction (1-4)",
    "WorkLifeBalance": "Work-Life Balance (1-4)",
    "StockOptionLevel": "Stock Option Level (0-3)",
    "YearsSinceLastPromotion": "Years Since Last Promotion",
    "DistanceFromHome": "Distance From Home (km)",
    "TrainingTimesLastYear": "Training Sessions / Year",
    "NumCompaniesWorked": "Prior Companies Worked",
}
comp = df.groupby("Attrition")[list(factors.keys())].mean().T
comp.index = comp.index.map(factors)
comp.columns = ["Stayed", "Left"]
comp["% Difference"] = ((comp["Left"] - comp["Stayed"]) / comp["Stayed"] * 100).round(1)
st.dataframe(comp.round(2), use_container_width=True)

st.caption(
    "These factors span very different scales (income in thousands vs. a 1-4 satisfaction "
    "score), so the chart below is normalized to % difference so every factor is directly "
    "comparable on one axis."
)
higher_is_risk = {
    "MonthlyIncome": False, "JobSatisfaction": False, "EnvironmentSatisfaction": False,
    "WorkLifeBalance": False, "StockOptionLevel": False, "YearsSinceLastPromotion": True,
    "DistanceFromHome": True, "TrainingTimesLastYear": False, "NumCompaniesWorked": True,
}
st.plotly_chart(build_diverging_pct_chart(df, factors, higher_is_risk), use_container_width=True)
with st.expander("See actual average values per factor (each own scale)"):
    st.plotly_chart(build_small_multiples_comparison(df, factors), use_container_width=True)

st.markdown(
    "<div style='background:#EEF0FF;border-left:4px solid #5B5FEF;color:#1A1A2E;padding:10px 14px;"
    "border-radius:6px'>💡 <b>Read this table row by row.</b> A large negative % difference "
    "for satisfaction/stock-option factors, or a large positive % difference for "
    "'Years Since Last Promotion' / 'Distance From Home', points to that factor being a "
    "genuine driver of attrition — not just a coincidence.</div>",
    unsafe_allow_html=True
)

st.divider()

# ------------------------------------------------------ recommendation engine
st.subheader("What-If: Estimated Impact of Retention Levers")
st.caption(
    "Simulates how the current watchlist's average risk score would move if a lever were "
    "applied — a lightweight way to prioritize investment, not a guarantee of the exact outcome."
)
active = scored[scored["Attrition"] == "No"].copy()
baseline_risk = active["AttritionRiskProb"].mean() * 100

levers = st.multiselect(
    "Select levers to simulate",
    ["Reduce OverTime for high-burnout staff", "Raise Stock Option Level by 1 tier",
     "Accelerate promotion for 3+ yr gap staff", "Improve Work-Life Balance by 1 point"],
    default=["Reduce OverTime for high-burnout staff"]
)

sim = active.copy()
if "Reduce OverTime for high-burnout staff" in levers:
    sim.loc[sim["OverTime"] == "Yes", "AttritionRiskProb"] *= 0.85
if "Raise Stock Option Level by 1 tier" in levers:
    sim["AttritionRiskProb"] *= 0.95
if "Accelerate promotion for 3+ yr gap staff" in levers:
    sim.loc[sim["YearsSinceLastPromotion"] >= 3, "AttritionRiskProb"] *= 0.90
if "Improve Work-Life Balance by 1 point" in levers:
    sim.loc[sim["WorkLifeBalance"] <= 2, "AttritionRiskProb"] *= 0.88

new_risk = sim["AttritionRiskProb"].mean() * 100
c1, c2, c3 = st.columns(3)
c1.metric("Baseline avg predicted risk", f"{baseline_risk:.1f}%")
c2.metric("Simulated avg predicted risk", f"{new_risk:.1f}%", delta=f"{new_risk-baseline_risk:.1f} pp")
c3.metric("Employees potentially retained*", f"{max(0,(baseline_risk-new_risk)/100*len(active)):.0f}")
st.caption("*Illustrative estimate based on proportional risk reduction, not a causal guarantee.")

st.divider()

# ------------------------------------------------------------- action list -
st.subheader("📋 Recommended Actions for People Managers")
actions = [
    ("🔴 High priority", "OverTime + low WorkLifeBalance staff",
     f"{((df['OverTime']=='Yes') & (df['WorkLifeBalance']<=2)).sum()} employees",
     "Review workload distribution; consider overtime caps or additional headcount in affected teams."),
    ("🔴 High priority", "No promotion in 3+ years",
     f"{(df['YearsSinceLastPromotion']>=3).sum()} employees",
     "Run a career-pathing review; even a lateral move or title change signals growth."),
    ("🟡 Medium priority", "Long commute (21km+)",
     f"{(df['DistanceFromHome']>20).sum()} employees",
     "Offer hybrid/remote flexibility or a relocation/commute stipend where feasible."),
    ("🟡 Medium priority", "Frequent travelers with low satisfaction",
     f"{((df['BusinessTravel']=='Travel_Frequently') & (df['JobSatisfaction']<=2)).sum()} employees",
     "Audit travel loads; rotate frequent-travel assignments across the team."),
    ("🟢 Monitor", "Low stock option level, high tenure",
     f"{((df['StockOptionLevel']==0) & (df['YearsAtCompany']>5)).sum()} employees",
     "Revisit long-tenure equity/retention bonus eligibility."),
]
act_df = pd.DataFrame(actions, columns=["Priority", "Segment", "Headcount", "Recommended Action"])
st.dataframe(act_df, use_container_width=True, height=250)

st.divider()
st.subheader("Wellbeing Support Interest (Estimated)")
st.caption(
    "Proxy for 'how many employees would attend a wellbeing seminar / speak to a counsellor': "
    "estimated from the High Burnout Risk + Red Complaint Risk population, since no direct "
    "RSVP/survey field exists in this dataset."
)
interested = df[(df["BurnoutBand"] == "High") | (df["ComplaintRiskLevel"] == "Red")]
pct_interested = len(interested) / len(df) * 100
st.metric("Estimated employees likely to engage with wellbeing support", f"{pct_interested:.1f}%",
          f"{len(interested)} employees")
