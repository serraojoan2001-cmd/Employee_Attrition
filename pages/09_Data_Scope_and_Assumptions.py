import streamlit as st
import pandas as pd
from utils import load_raw, engineer_features, inject_theme

st.set_page_config(page_title="Data Scope & Assumptions", page_icon="📋", layout="wide")

inject_theme()
st.title("📋 Data Scope & Assumptions")
st.caption(
    "A direct, honest answer key against every question in the requirements document — "
    "what's answered with real data, what's a labelled proxy, and what genuinely needs data "
    "this dataset doesn't contain."
)

df = engineer_features(load_raw())

st.subheader("Legend")
l1, l2, l3 = st.columns(3)
l1.success("✅ Direct — answered straight from the CSV columns")
l2.warning("🟡 Proxy — no exact field exists, so a clearly-labelled stand-in metric is used")
l3.error("⛔ Unavailable — this dataset has no field for it at all; a new data source is needed")

st.divider()

rows = [
    ("✅ Direct", "What is the employee retention rate / attrition rate?",
     f"Current snapshot: **{100-df['AttritionFlag'].mean()*100:.1f}%** retention / "
     f"**{df['AttritionFlag'].mean()*100:.1f}%** attrition.",
     "The dataset is a single point-in-time extract, not a 2-year time series, so we report "
     "the current rate rather than a 2-year trend line. If historical monthly/quarterly "
     "headcount snapshots are exported going forward, the Executive Overview page can plot "
     "a true trend line."),
    ("⛔ Unavailable", "Change in an employee's performance over the past 2 years "
     "(golden employee lagging / demotivated?)",
     "Cannot be computed.",
     "`PerformanceRating` is a single current value, not a history. Capturing rating at each "
     "review cycle (not just the latest) would unlock this."),
    ("✅ Direct", "Which department's performance is affected most? Root cause / outliers?",
     "See the Deep Drill-Down page — department-level satisfaction, overtime share and "
     "attrition are all computed live, with a boxplot showing every individual data point "
     "(including outliers).",
     None),
    ("🟡 Proxy", "Percentage of employees feeling burned out today",
     f"**{(df['BurnoutBand']=='High').mean()*100:.1f}%** flagged High Burnout Risk.",
     "Built from OverTime + Work-Life Balance + Job/Environment Satisfaction + promotion gap "
     "— there's no direct 'I feel burned out' survey question in the data."),
    ("✅ Direct", "Causes of burnout (long hours, fewer benefits, no appreciation)",
     "See Overall Data Analysis → Satisfaction & Wellbeing tab, and the Classification page's "
     "feature-importance chart — OverTime, low WorkLifeBalance and low StockOptionLevel are "
     "all directly measured and rank as top drivers.",
     None),
    ("✅ Direct", "When was the employee last promoted? Skillset of employees promoted "
     "every 2 years",
     "`YearsSinceLastPromotion` gives exact recency; the Deep Drill-Down page's association "
     "table shows which EducationField / JobRole / TrainingTimesLastYear groups have the "
     "highest promotion rate.",
     None),
    ("✅ Direct", "% promoted in last 2 years vs not",
     f"**{(df['RecentlyPromoted']=='Promoted <=2 yrs ago').mean()*100:.1f}%** promoted within "
     f"2 years vs **{(df['RecentlyPromoted']!='Promoted <=2 yrs ago').mean()*100:.1f}%** not.",
     None),
    ("🟡 Proxy", "% of employees planning to leave in the next year, and why",
     "See the Classification Analysis page's Early-Warning Watchlist — the % of *active* "
     "employees above the chosen risk threshold, with a per-employee 'Top Risk Factors' "
     "explanation.",
     "This is a model-predicted likelihood based on historical leaver patterns, not a stated "
     "intention — there's no exit-intent survey field."),
    ("🟡 Proxy", "% mentally exhausted/frustrated vs okay",
     f"Using the satisfaction composite: **{(df['ComplaintRiskLevel']=='Red').mean()*100:.1f}%** "
     f"Red (lowest), **{(df['ComplaintRiskLevel']=='Yellow').mean()*100:.1f}%** Yellow, "
     f"**{(df['ComplaintRiskLevel']=='Green').mean()*100:.1f}%** Green.",
     "No direct sentiment/exhaustion survey field exists; composite satisfaction is the "
     "closest available signal."),
    ("🟡 Proxy", "How many would attend a wellbeing seminar / speak to a counsellor?",
     "See Retention Playbook page — estimated from the High Burnout Risk + Red Complaint Risk "
     "population.",
     "No RSVP/interest survey field exists; this is an estimated addressable population, not "
     "a confirmed head count."),
    ("⛔ Unavailable", "% of employees who feel discriminated against, and its contribution "
     "to customer attrition",
     "Cannot be computed.",
     "No discrimination-survey field, and **no customer table of any kind** exists in this "
     "dataset, so a link to customer attrition cannot be established from this data."),
    ("⛔ Unavailable", "Complaint categorisation (red/yellow/green) from a live complaints system",
     "Approximated only.",
     "There's no complaint-ticket log. The Clustering Analysis page repurposes the "
     "satisfaction composite into a Red/Yellow/Green view as the closest available stand-in "
     "— replace with real complaint data as soon as it's tracked."),
    ("⛔ Unavailable", "% who would stay if given extra comp / group activities / "
     "seminars / spot awards",
     "Cannot be computed.",
     "These are hypothetical survey questions ('would you stay if...') that require a "
     "dedicated employee survey; nothing in this HR extract simulates stated preference."),
    ("⛔ Unavailable", "Customer retention rate, attrition rate, and reasons customers leave",
     "Cannot be computed.",
     "This dataset is 100% employee records — it contains no customer table, so all "
     "customer-side questions need a separate CRM/customer dataset joined in."),
    ("✅ Direct (algorithm)", "Clustering: complaint segmentation",
     "Implemented via K-Means on satisfaction features — Clustering Analysis page.", None),
    ("✅ Direct (algorithm)", "Association rule: skillset of promoted vs not",
     "Implemented as a lift-based association table (category promotion rate ÷ baseline "
     "rate) — Deep Drill-Down page.", None),
]

for status, question, answer, note in rows:
    icon_color = {"✅": "#EAF6EC", "🟡": "#FFF9E5", "⛔": "#FFF1EA"}[status[0]]
    st.markdown(
        f"<div style='background:{icon_color};color:#1A1A2E;padding:12px 16px;border-radius:8px;"
        f"margin-bottom:10px'><b>{status}</b> &nbsp; {question}<br>"
        f"<span style='opacity:0.9'>{answer}</span>"
        + (f"<br><span style='opacity:0.65;font-size:0.85rem'>{note}</span>" if note else "")
        + "</div>",
        unsafe_allow_html=True
    )

st.divider()
st.subheader("Recommended data to start collecting")
st.markdown("""
- **Exit-interview reason codes** (Compensation / Manager / Career growth / Commute / Personal / Other)
- **Leave-type field** (Parental, Medical, Sabbatical, Bereavement) — critical so leave is never confused with attrition risk
- **Time-stamped performance ratings** (per review cycle, not just latest)
- **Employee engagement / pulse survey** results (burnout, discrimination, seminar interest, "would you stay if..." questions)
- **Complaint / grievance ticket log** with severity
- **Customer satisfaction & churn table**, joinable to the employees who served each account
""")
