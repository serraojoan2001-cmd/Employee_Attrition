"""
utils.py
=========
Shared data-loading, feature-engineering, and modelling utilities for the
Employee Attrition Intelligence Dashboard.

DESIGN PRINCIPLES (read this before editing):
1. We NEVER delete or hide an employee record. Outliers are flagged and
   winsorized ONLY inside the copy used for model *training*, never in the
   copy used for display/reporting.
2. Gender, MaritalStatus and Age are kept for descriptive / demographic
   analysis, but are EXCLUDED from the predictive "who is at risk of
   leaving" model features. This avoids the model ever learning to flag
   someone as a flight-risk because of a protected characteristic (e.g. a
   woman on maternity/parental leave, an older employee, a married
   employee). This is a deliberate responsible-AI choice, not an oversight.
3. This CSV (the classic IBM HR Attrition dataset) is a SINGLE SNAPSHOT in
   time. It has no exit-interview reason field, no historical trend of
   performance over multiple years, no employee-survey text, and no
   customer table at all. Anywhere the source Word doc asks a question that
   needs that kind of data, we say so explicitly instead of inventing
   numbers. Where a reasonable proxy exists from the columns we DO have, we
   build it and label it clearly as a "modelled proxy".
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    r2_score, mean_absolute_error
)
from sklearn.linear_model import LinearRegression

DATA_PATH = "data/EA.csv"

# Columns that are constant / non-informative in this dataset
DROP_COLS = ["EmployeeCount", "StandardHours", "Over18"]

# Protected / sensitive attributes -> descriptive analysis only, NEVER used
# to train the "flight risk" predictive model.
PROTECTED_COLS = ["Gender", "MaritalStatus", "Age"]

DEMOGRAPHIC_COLS = [
    "Age", "Gender", "MaritalStatus", "Education", "EducationField",
    "DistanceFromHome", "Department", "JobRole", "BusinessTravel",
]

SATISFACTION_COLS = [
    "EnvironmentSatisfaction", "JobSatisfaction",
    "RelationshipSatisfaction", "WorkLifeBalance",
]


# --------------------------------------------------------------------------
# LOADING & FEATURE ENGINEERING
# --------------------------------------------------------------------------
@st.cache_data
def load_raw(path=DATA_PATH):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    return df


def _iqr_flags(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return (series < lo) | (series > hi)


@st.cache_data
def engineer_features(df):
    df = df.copy()
    df["AttritionFlag"] = (df["Attrition"] == "Yes").astype(int)

    # --- bands for readable charts ---
    df["AgeGroup"] = pd.cut(
        df["Age"], bins=[17, 25, 35, 45, 55, 65],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65"]
    )
    df["TenureGroup"] = pd.cut(
        df["YearsAtCompany"], bins=[-1, 1, 3, 6, 10, 15, 100],
        labels=["0-1", "2-3", "4-6", "7-10", "11-15", "16+"]
    )
    df["IncomeBand"] = pd.qcut(
        df["MonthlyIncome"], q=4,
        labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]
    )
    df["DistanceBand"] = pd.cut(
        df["DistanceFromHome"], bins=[-1, 5, 10, 20, 100],
        labels=["0-5 km", "6-10 km", "11-20 km", "21+ km"]
    )
    df["RecentlyPromoted"] = (df["YearsSinceLastPromotion"] <= 2).map(
        {True: "Promoted <=2 yrs ago", False: "Not promoted in 3+ yrs"}
    )

    # --- composite wellbeing / burnout proxy ---
    df["SatisfactionComposite"] = df[SATISFACTION_COLS].mean(axis=1)
    df["BurnoutRiskScore"] = (
        (df["OverTime"] == "Yes").astype(int) * 25
        + (df["WorkLifeBalance"] <= 2).astype(int) * 25
        + (df["JobSatisfaction"] <= 2).astype(int) * 25
        + (df["EnvironmentSatisfaction"] <= 2).astype(int) * 15
        + (df["YearsSinceLastPromotion"] >= 4).astype(int) * 10
    )
    df["BurnoutBand"] = pd.cut(
        df["BurnoutRiskScore"], bins=[-1, 24, 49, 100],
        labels=["Low", "Moderate", "High"]
    )

    # --- complaint-risk (Red/Yellow/Green) via satisfaction composite ---
    # Proxy for the "categorize complaints red/yellow/green" ask: without
    # real complaint-ticket data, we use the composite satisfaction score,
    # which is the closest true signal this dataset offers.
    df["ComplaintRiskLevel"] = pd.cut(
        df["SatisfactionComposite"], bins=[0, 2.0, 3.0, 4.1],
        labels=["Red", "Yellow", "Green"]
    )

    # --- outlier flags (numeric columns), NEVER used to drop rows ---
    outlier_cols = ["Age", "MonthlyIncome", "DistanceFromHome",
                     "TotalWorkingYears", "NumCompaniesWorked"]
    flags = pd.DataFrame({c: _iqr_flags(df[c]) for c in outlier_cols})
    df["IsStatisticalOutlier"] = flags.any(axis=1)

    # --- protected-leave-aware note flag ---
    # This dataset has no leave-type field. We flag short-tenure / gap-like
    # patterns (very low TrainingTimesLastYear + short YearsInCurrentRole +
    # NOT flagged as attrition) as "possible leave/sabbatical pattern" so a
    # people manager double-checks before treating them as disengaged. This
    # is a cautious heuristic, not a certainty, and is never applied to
    # employees who have already left (Attrition = Yes), since the point is
    # to avoid mis-flagging *active* employees on leave as attrition risks.
    df["PossibleLeavePattern"] = (
        (df["Attrition"] == "No")
        & (df["YearsInCurrentRole"] <= 1)
        & (df["TrainingTimesLastYear"] == 0)
    )

    return df


def winsorize_for_modeling(df, cols):
    """Cap outliers at 1.5*IQR fences for MODEL TRAINING ONLY. Returns a
    fresh copy; the display copy elsewhere is never touched."""
    df = df.copy()
    for c in cols:
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df[c] = df[c].clip(lo, hi)
    return df


# --------------------------------------------------------------------------
# CLASSIFICATION: who is likely to leave
# --------------------------------------------------------------------------
CLASSIFICATION_FEATURES = [
    "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "NumCompaniesWorked", "OverTime", "PercentSalaryHike",
    "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel",
    "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance",
    "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
    "YearsWithCurrManager", "BusinessTravel", "Department", "JobRole",
    "EducationField",
]  # Gender / MaritalStatus / Age deliberately excluded — see module docstring


@st.cache_resource
def train_classification_model(df):
    data = winsorize_for_modeling(
        df, ["MonthlyIncome", "DistanceFromHome", "NumCompaniesWorked",
             "TotalWorkingYears"]
    )
    X = data[CLASSIFICATION_FEATURES].copy()
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        X[c] = le.fit_transform(X[c])
        encoders[c] = le
    y = data["AttritionFlag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=400, max_depth=8, min_samples_leaf=3,
        class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    importances = pd.Series(model.feature_importances_, index=X.columns) \
        .sort_values(ascending=False)

    # Score EVERY current employee (whole dataset) for the "who might leave"
    # early-warning list
    full_proba = model.predict_proba(X)[:, 1]
    scored = df.copy()
    scored["AttritionRiskProb"] = full_proba

    return model, metrics, importances, scored, encoders


def top_risk_drivers_for_employee(row, importances, df_means, top_n=3):
    """Very lightweight, explainable 'why is this person at risk' heuristic:
    compare the employee's values on the top global-importance features to
    the company average and report the ones that push risk up."""
    reasons = []
    for feat in importances.index[:8]:
        if feat not in row.index or feat not in df_means.index:
            continue
        val = row[feat]
        mean = df_means[feat]
        if not isinstance(val, (int, float, np.integer, np.floating)):
            continue
        if feat in ["JobSatisfaction", "EnvironmentSatisfaction",
                     "WorkLifeBalance", "RelationshipSatisfaction",
                     "JobInvolvement", "StockOptionLevel"]:
            if val < mean:
                reasons.append(feat)
        elif feat in ["YearsSinceLastPromotion", "DistanceFromHome",
                       "NumCompaniesWorked"]:
            if val > mean:
                reasons.append(feat)
        elif feat == "MonthlyIncome":
            if val < mean:
                reasons.append("MonthlyIncome (below avg)")
        if len(reasons) >= top_n:
            break
    return reasons


# --------------------------------------------------------------------------
# CLUSTERING
# --------------------------------------------------------------------------
CLUSTER_FEATURES = [
    "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance",
    "RelationshipSatisfaction", "MonthlyIncome", "YearsAtCompany",
    "DistanceFromHome", "NumCompaniesWorked", "JobInvolvement",
]


@st.cache_resource
def train_clustering(df, k=4):
    data = winsorize_for_modeling(
        df, ["MonthlyIncome", "DistanceFromHome", "NumCompaniesWorked"]
    )
    X = data[CLUSTER_FEATURES].copy()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(Xs)

    clustered = df.copy()
    clustered["Segment"] = labels

    profile = clustered.groupby("Segment").agg(
        Employees=("EmployeeNumber", "count"),
        AttritionRate=("AttritionFlag", "mean"),
        AvgSatisfaction=("SatisfactionComposite", "mean"),
        AvgIncome=("MonthlyIncome", "mean"),
        AvgTenure=("YearsAtCompany", "mean"),
        AvgDistance=("DistanceFromHome", "mean"),
    ).reset_index()
    profile["AttritionRate"] = (profile["AttritionRate"] * 100).round(1)

    # Human-readable label per segment based on its profile
    def label_segment(r):
        tag = []
        tag.append("High Attrition" if r["AttritionRate"] > profile["AttritionRate"].mean() else "Stable")
        tag.append("Low Satisfaction" if r["AvgSatisfaction"] < clustered["SatisfactionComposite"].mean() else "Engaged")
        return " / ".join(tag)
    profile["Label"] = profile.apply(label_segment, axis=1)

    return clustered, profile, km, scaler


# --------------------------------------------------------------------------
# REGRESSION
# --------------------------------------------------------------------------
REGRESSION_FEATURES = [
    "JobLevel", "TotalWorkingYears", "YearsAtCompany", "Education",
    "PerformanceRating", "PercentSalaryHike", "JobInvolvement",
    "TrainingTimesLastYear", "Department", "JobRole", "BusinessTravel",
]


@st.cache_resource
def train_regression_model(df, target="MonthlyIncome"):
    data = df.copy()
    X = data[REGRESSION_FEATURES].copy()
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    for c in cat_cols:
        X[c] = LabelEncoder().fit_transform(X[c])
    y = data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=300, max_depth=8, random_state=42
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = {
        "r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
    }
    importances = pd.Series(model.feature_importances_, index=X.columns) \
        .sort_values(ascending=False)

    lin = LinearRegression().fit(X_train, y_train)
    lin_pred = lin.predict(X_test)
    lin_metrics = {
        "r2": r2_score(y_test, lin_pred),
        "mae": mean_absolute_error(y_test, lin_pred),
    }

    return model, metrics, importances, lin_metrics, X_test, y_test, pred


# --------------------------------------------------------------------------
# ASSOCIATION-RULE STYLE ANALYSIS (promotion drivers)
# --------------------------------------------------------------------------
def promotion_association(df):
    """Simple, dependency-light 'association' view: for each categorical
    attribute, compare the share of 'recently promoted' employees within
    each category vs the company baseline, highlighting combinations most
    linked to being promoted within 2 years."""
    base_rate = (df["RecentlyPromoted"] == "Promoted <=2 yrs ago").mean()
    rows = []
    for col in ["EducationField", "JobRole", "Department", "JobInvolvement",
                "TrainingTimesLastYear", "PerformanceRating"]:
        grp = df.groupby(col)["RecentlyPromoted"].apply(
            lambda s: (s == "Promoted <=2 yrs ago").mean()
        )
        for cat, rate in grp.items():
            rows.append({
                "Attribute": col, "Category": str(cat),
                "PromotionRate": round(rate * 100, 1),
                "LiftVsBaseline": round(rate / base_rate, 2) if base_rate else np.nan,
                "SampleSize": (df[col] == cat).sum(),
            })
    out = pd.DataFrame(rows)
    out = out[out["SampleSize"] >= 15].sort_values("LiftVsBaseline", ascending=False)
    return out, base_rate


# --------------------------------------------------------------------------
# INDUSTRY BENCHMARKS (public, widely cited figures — for context only)
# --------------------------------------------------------------------------
INDUSTRY_BENCHMARKS = {
    "avg_attrition_rate": 15.0,   # % — typical overall corporate benchmark range 10-20%
    "avg_overtime_share": 25.0,   # % of workforce regularly working overtime
    "avg_promotion_cycle_years": 3.0,
}


# --------------------------------------------------------------------------
# CHART HELPERS — fix for "one bar drowns out the rest" scale problem
# --------------------------------------------------------------------------
def build_diverging_pct_chart(df, factor_labels, higher_is_risk, group_col="Attrition"):
    """Single normalized view: % difference of 'Left' vs 'Stayed' for every
    factor on ONE common percentage scale, so factors with very different
    raw units (income in thousands vs a 1-4 satisfaction score) are finally
    directly comparable in a single glance.

    factor_labels: {column: display label}
    higher_is_risk: {column: True/False} — True if a HIGHER value among
        leavers signals risk (e.g. DistanceFromHome); False if a LOWER
        value among leavers signals risk (e.g. JobSatisfaction, income).
    """
    cols = list(factor_labels.keys())
    means = df.groupby(group_col)[cols].mean()
    stayed = means.loc["No"]
    left = means.loc["Yes"]
    pct_diff = ((left - stayed) / stayed.replace(0, np.nan) * 100).round(1)

    d = pd.DataFrame({
        "Column": cols,
        "Factor": [factor_labels[c] for c in cols],
        "PctDiff": [pct_diff[c] for c in cols],
    }).sort_values("PctDiff")

    colors = []
    for _, r in d.iterrows():
        risk_if_higher = higher_is_risk.get(r["Column"], True)
        bad = (r["PctDiff"] > 0) if risk_if_higher else (r["PctDiff"] < 0)
        colors.append("#E0764A" if bad else "#4CAF7D")

    fig = go.Figure(go.Bar(
        x=d["PctDiff"], y=d["Factor"], orientation="h",
        marker_color=colors,
        text=[f"{v:+.1f}%" for v in d["PctDiff"]],
        textposition="outside",
    ))
    fig.add_vline(x=0, line_color="#B0B0C0")
    fig.update_layout(
        height=90 + 42 * len(cols),
        xaxis_title="% difference — Employees Who Left vs. Employees Who Stayed",
        margin=dict(l=10, t=30, r=40),
        plot_bgcolor="white", paper_bgcolor="white",
        font_color="#1A1A2E",
    )
    return fig


def build_small_multiples_comparison(df, factor_labels, group_col="Attrition", ncols=3):
    """One mini bar-chart PER factor, each with its own auto-scaled y-axis,
    so the actual values are still visible (unlike a single shared-axis
    chart) but no factor's scale drowns out another's."""
    group_map = {"No": "Stayed", "Yes": "Left"}
    colors = {"Stayed": "#5B5FEF", "Left": "#E0764A"}
    cols = list(factor_labels.keys())
    n = len(cols)
    nrows = -(-n // ncols)
    fig = make_subplots(rows=nrows, cols=ncols,
                         subplot_titles=[factor_labels[c] for c in cols])
    means = df.groupby(group_col)[cols].mean()

    for i, c in enumerate(cols):
        r, cc = i // ncols + 1, i % ncols + 1
        x_labels, y_vals, bar_colors = [], [], []
        for raw_key, disp in group_map.items():
            if raw_key in means.index:
                x_labels.append(disp)
                y_vals.append(means.loc[raw_key, c])
                bar_colors.append(colors[disp])
        fig.add_trace(
            go.Bar(x=x_labels, y=y_vals, marker_color=bar_colors,
                   text=[f"{v:,.1f}" for v in y_vals], textposition="outside",
                   showlegend=False),
            row=r, col=cc
        )
    fig.update_layout(height=230 * nrows, margin=dict(t=60, b=10),
                       plot_bgcolor="white", paper_bgcolor="white",
                       font_color="#1A1A2E")
    fig.update_annotations(font_color="#1A1A2E")
    return fig


# --------------------------------------------------------------------------
# PERSONA ANALYSIS — rule-based, mutually-exclusive employee personas
# --------------------------------------------------------------------------
PERSONA_RULES = [
    ("🔥 Burning Out",
     lambda d: (d["OverTime"] == "Yes") & (d["WorkLifeBalance"] <= 2) & (d["JobSatisfaction"] <= 2),
     "Heavy overtime combined with poor work-life balance and low job satisfaction.",
     "Audit workload immediately; cap overtime and rebalance team assignments."),
    ("💰 Underpaid Veteran",
     lambda d: (d["YearsAtCompany"] >= 5) & (d["IncomeBand"].isin(["Q1 (Lowest)", "Q2"])) & (d["StockOptionLevel"] == 0),
     "5+ years of tenure but still in the bottom half of pay with no equity.",
     "Priority compensation review; consider retention bonus or stock grant."),
    ("🚀 Stalled Climber",
     lambda d: (d["YearsSinceLastPromotion"] >= 4) & (d["PerformanceRating"] >= 3) & (d["JobInvolvement"] >= 3),
     "Strong performer, highly involved, but no promotion in 4+ years.",
     "Fast-track a career conversation — title change, stretch project, or promotion case."),
    ("🧭 Restless Explorer",
     lambda d: (d["NumCompaniesWorked"] >= 4) & (d["YearsAtCompany"] <= 3),
     "History of frequently switching employers, and still early in tenure here.",
     "Extra onboarding investment and early check-ins to build stickiness."),
    ("🚗 Long-Haul Commuter",
     lambda d: (d["DistanceFromHome"] > 15) & (d["WorkLifeBalance"] <= 2),
     "Long commute paired with poor work-life balance.",
     "Offer hybrid/remote flexibility or a commute stipend."),
    ("🌱 New & Unsettled",
     lambda d: (d["YearsAtCompany"] <= 1) & (d["TrainingTimesLastYear"] == 0),
     "Very new hire with zero training sessions so far.",
     "Assign a mentor and get them into a training session in the first 90 days."),
    ("🏆 Engaged Loyalist",
     lambda d: (d["JobSatisfaction"] >= 3) & (d["WorkLifeBalance"] >= 3) & (d["YearsAtCompany"] >= 3),
     "Satisfied, good work-life balance, and already tenured — your retention baseline.",
     "Protect this group's conditions; use them as internal referral / mentor champions."),
]
PERSONA_DEFAULT = (
    "⚪ Steady Contributor",
    "Doesn't fit a strong pattern above — a generally stable, average profile.",
    "Standard engagement cadence; no urgent action needed."
)


@st.cache_data
def build_personas(df):
    df = df.copy()
    df["Persona"] = PERSONA_DEFAULT[0]
    df["PersonaDescription"] = PERSONA_DEFAULT[1]
    df["PersonaAction"] = PERSONA_DEFAULT[2]
    # Apply rules in order; first match wins (keeps personas mutually exclusive)
    already_assigned = pd.Series(False, index=df.index)
    for name, rule, desc, action in PERSONA_RULES:
        mask = rule(df) & (~already_assigned)
        df.loc[mask, "Persona"] = name
        df.loc[mask, "PersonaDescription"] = desc
        df.loc[mask, "PersonaAction"] = action
        already_assigned |= mask

    summary = df.groupby("Persona").agg(
        Employees=("EmployeeNumber", "count"),
        AttritionRate=("AttritionFlag", "mean"),
        AvgIncome=("MonthlyIncome", "mean"),
        AvgSatisfaction=("SatisfactionComposite", "mean"),
        AvgTenure=("YearsAtCompany", "mean"),
        Description=("PersonaDescription", "first"),
        Action=("PersonaAction", "first"),
    ).reset_index()
    summary["AttritionRate"] = (summary["AttritionRate"] * 100).round(1)
    summary["Share %"] = (summary["Employees"] / len(df) * 100).round(1)
    summary["AvgIncome"] = summary["AvgIncome"].round(0)
    summary["AvgSatisfaction"] = summary["AvgSatisfaction"].round(2)
    summary["AvgTenure"] = summary["AvgTenure"].round(1)
    summary = summary.sort_values("AttritionRate", ascending=False)
    return df, summary


# --------------------------------------------------------------------------
# PREDICTIVE ANALYSIS — single-employee predictor & workforce forecast
# --------------------------------------------------------------------------
def get_feature_defaults(df):
    """Median/mode defaults for every classification feature, used to
    pre-fill fields the user doesn't explicitly set in the predictor form."""
    defaults = {}
    for c in CLASSIFICATION_FEATURES:
        if pd.api.types.is_numeric_dtype(df[c]):
            defaults[c] = df[c].median()
        else:
            defaults[c] = df[c].mode().iloc[0]
    return defaults


def predict_single_employee(model, encoders, input_dict):
    """Score one hypothetical/real employee described by input_dict
    (must contain every key in CLASSIFICATION_FEATURES)."""
    row = pd.DataFrame([input_dict])[CLASSIFICATION_FEATURES].copy()
    for c, le in encoders.items():
        if c in row.columns:
            val = row.at[0, c]
            if val not in le.classes_:
                val = le.classes_[0]  # safe fallback for an unseen category
            row[c] = le.transform([val])
    return float(model.predict_proba(row)[0, 1])


def forecast_attrition(df, months=12):
    """Simple, clearly-labelled projection: converts the CURRENT overall
    attrition rate into an implied monthly hazard rate, then projects
    expected cumulative leavers over the next N months assuming today's
    conditions persist. This is a planning estimate, not a guarantee."""
    headcount = len(df)
    annual_rate = df["AttritionFlag"].mean()
    monthly_rate = 1 - (1 - annual_rate) ** (1 / 12)
    rows = []
    remaining = headcount
    cum_leavers = 0
    for m in range(1, months + 1):
        leavers_this_month = remaining * monthly_rate
        cum_leavers += leavers_this_month
        remaining -= leavers_this_month
        rows.append({"Month": m, "ExpectedLeaversThisMonth": leavers_this_month,
                     "CumulativeExpectedLeavers": cum_leavers,
                     "ProjectedRemainingHeadcount": remaining})
    return pd.DataFrame(rows), annual_rate, monthly_rate


def estimate_attrition_cost(df, forecast_df, replacement_cost_multiple=1.0):
    """Rule-of-thumb HR cost estimate: replacement cost ≈ multiple × annual
    salary per departure (commonly cited industry range is 0.5x-2x annual
    salary depending on role seniority; default here is a conservative 1x)."""
    avg_annual_salary = df["MonthlyIncome"].mean() * 12
    total_expected_leavers = forecast_df["ExpectedLeaversThisMonth"].sum()
    est_cost = total_expected_leavers * avg_annual_salary * replacement_cost_multiple
    return est_cost, total_expected_leavers, avg_annual_salary


# --------------------------------------------------------------------------
# THEME (CSS injection — works without a .streamlit/config.toml file)
# --------------------------------------------------------------------------
def inject_theme():
    """Call this once at the top of every page. Forces a readable LIGHT
    theme purely through CSS — no .streamlit/config.toml file required.

    Why this needs to be this thorough: Streamlit's built-in widgets
    (sidebar, selectboxes, sliders, tabs, dataframes, buttons) render using
    Streamlit's own internal theme variables, not just page CSS. Without a
    config.toml, that internal theme can silently follow the visitor's
    browser/OS dark-mode setting, which fights a simple background/text
    override. So below we override Streamlit's actual CSS variables AND
    every individual widget container, with !important everywhere, so nothing
    can slip back into a dark/mismatched look."""
    st.markdown("""
    <style>
    :root, html, body, .stApp {
        color-scheme: light !important;
        --background-color: #FFFFFF !important;
        --secondary-background-color: #F4F5F9 !important;
        --text-color: #1A1A2E !important;
        --primary-color: #5B5FEF !important;
    }
    .stApp {
        background-color: #FFFFFF !important;
        color: #1A1A2E !important;
    }
    header[data-testid="stHeader"], div[data-testid="stToolbar"],
    div[data-testid="stDecoration"], div[data-testid="stStatusWidget"] {
        background-color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #F4F5F9 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #1A1A2E !important;
    }
    /* Universal text color fallback — catches anything not explicitly listed */
    .stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp div,
    h1, h2, h3, h4, h5, h6, .stMarkdown, .stCaption, .stText,
    [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] {
        color: #1A1A2E !important;
    }
    /* Metrics */
    [data-testid="stMetric"] {
        background-color: #F7F8FC !important;
        border: 1px solid #E1E3EC !important;
        border-radius: 10px;
        padding: 14px 16px 6px 16px;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * { color: #4A4A5A !important; }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] * { color: #1A1A2E !important; }
    [data-testid="stMetricDelta"] * { color: inherit !important; }
    /* Buttons */
    .stButton button, .stDownloadButton button {
        background-color: #FFFFFF !important;
        color: #1A1A2E !important;
        border: 1px solid #D0D3E0 !important;
    }
    /* Selectbox / Multiselect / Slider / Text inputs (BaseWeb components) */
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] {
        background-color: #FFFFFF !important;
        color: #1A1A2E !important;
        border-color: #D0D3E0 !important;
    }
    div[data-baseweb="select"] * , div[data-baseweb="popover"] * {
        color: #1A1A2E !important;
    }
    ul[data-testid="stSelectboxVirtualDropdown"], div[data-baseweb="popover"] {
        background-color: #FFFFFF !important;
    }
    div[data-baseweb="slider"] * { color: #1A1A2E !important; }
    /* Tabs */
    button[data-baseweb="tab"] { color: #4A4A5A !important; background-color: transparent !important; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #5B5FEF !important; }
    div[data-baseweb="tab-highlight"] { background-color: #5B5FEF !important; }
    div[data-baseweb="tab-border"] { background-color: #E1E3EC !important; }
    /* Expander */
    details, summary {
        background-color: #FFFFFF !important;
        color: #1A1A2E !important;
    }
    /* DataFrame / Table wrapper (grid canvas itself follows Streamlit's
       reported theme, which the variables above already fix) */
    div[data-testid="stDataFrame"], div[data-testid="stTable"] {
        background-color: #FFFFFF !important;
    }
    /* Alerts (st.error / st.warning / st.success / st.info) keep their own
       readable palettes already — left untouched intentionally */
    .insight-box {
        background-color: #EEF0FF !important;
        border-left: 4px solid #5B5FEF;
        color: #1A1A2E !important;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 10px;
    }
    .insight-box * { color: #1A1A2E !important; }
    .limitation-box {
        background-color: #FFF1EA !important;
        border-left: 4px solid #E0764A;
        color: #1A1A2E !important;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 10px;
        font-size: 0.9rem;
    }
    .limitation-box * { color: #1A1A2E !important; }
    </style>
    """, unsafe_allow_html=True)
