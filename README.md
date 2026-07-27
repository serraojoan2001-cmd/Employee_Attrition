# Employee Attrition Intelligence Dashboard

A multi-page Streamlit dashboard built on the IBM-style HR Attrition dataset
(`data/EA.csv`) to help People Managers understand **why attrition is rising,
who is at risk, why people actually stay, and what to do about it.**

---

## 1. What's in the dashboard

| Page | Purpose |
|---|---|
| **Executive Overview** (`app.py`) | Company-wide KPIs, attrition by department/role, complaint-risk split, benchmark gauges vs. industry reference points |
| **Overall Data Analysis** | Univariate + bivariate analysis of every demographic, work, satisfaction, compensation and career column |
| **Classification Analysis** | Random Forest model predicting which *active* employees are likely to leave, an early-warning watchlist, and per-employee "why" |
| **Clustering Analysis** | K-Means employee segmentation + a Red/Yellow/Green complaint-risk view |
| **Regression Analysis** | What drives pay (`MonthlyIncome`) and other continuous outcomes; a lightweight pay-equity check |
| **Deep Drill-Down** | Free-form cross-tab explorer, department root-cause view with outlier boxplots, promotion "association" table |
| **Retention Playbook** | Normalized stayers-vs-leavers comparison, a what-if lever simulator, and a prioritized manager action list |
| **Persona Analysis** | Rule-based, mutually-exclusive employee personas (e.g. "Burning Out", "Underpaid Veteran", "Engaged Loyalist") with per-persona attrition rate and recommended action |
| **Predictive Analysis** | Score any individual/hypothetical employee live, a 12-month attrition forecast, and an estimated financial cost of attrition |
| **Data Scope & Assumptions** | A direct answer key against *every* question in the original requirements document — flags what's answered directly, what's a labelled proxy, and what genuinely needs data this file doesn't have |

## 2. Algorithms used, and why

| Algorithm | Where | Why it was chosen | How to leverage it |
|---|---|---|---|
| **Random Forest Classifier** | Classification Analysis | Handles mixed categorical/numeric HR data well, gives feature importances that are easy to explain to non-technical managers, and outputs a probability (not just Yes/No) for triage | Sort the "who might leave" watchlist by risk %; intervene with the highest-risk, highest-value employees first |
| **K-Means Clustering** | Clustering Analysis | Unsupervised — finds natural employee segments (e.g. "high commute / low satisfaction") without needing a labelled outcome | Target retention programs at the specific segment driving the most attrition, instead of a one-size-fits-all policy |
| **Random Forest Regressor + Linear Regression** | Regression Analysis | Random Forest captures non-linear pay drivers; Linear Regression gives an interpretable baseline to sanity-check it | Flag employees whose actual pay sits well below what their experience/level/performance would predict — a pay-equity early warning |
| **Lift-based association analysis** | Deep Drill-Down | A lightweight, dependency-free stand-in for market-basket-style association rules (no need for `mlxtend`/Apriori overhead on this feature set) | Identify which education fields / roles / training patterns are most linked to getting promoted, to inform career-pathing |
| **IQR outlier flagging (never row-deletion)** | `utils.py` → used across pages | Statistical outliers are **flagged, not deleted** — for model *training* they are winsorized (capped) so a handful of extreme values don't distort the model, but every employee always remains visible in every chart and table | Managers can always see the full population, including edge cases, and decide for themselves whether an "outlier" is a data issue or a real story (e.g. a long-tenured outstanding performer) |

### Responsible-AI guardrail
`Gender`, `MaritalStatus` and `Age` are used for **descriptive** analysis
throughout the dashboard, but are **deliberately excluded** from the
predictive classification/regression feature sets (see `CLASSIFICATION_FEATURES`
and `REGRESSION_FEATURES` in `utils.py`). This means the "who might leave"
model can never learn to flag someone as a flight risk because of a
protected characteristic — e.g., a woman returning from parental leave.
`PossibleLeavePattern` is a cautious heuristic flag (short tenure + zero
training sessions, and **only** for currently active employees) that nudges
a manager to double-check context before acting on a risk score.

## 3. Important data-scope note

This CSV is a **single point-in-time snapshot**. It does not contain:
exit-interview reasons, a leave-type field, multi-year performance history,
employee survey/sentiment text, a complaint-ticket log, or any customer
data. Wherever the original requirements document asks a question that
needs one of those, the **Data Scope & Assumptions** page says so plainly
and either (a) builds a clearly-labelled proxy from the columns that do
exist, or (b) states the data source that would be needed. Nothing is
silently invented.

## 4. Running locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. Navigate between pages using the
sidebar.

## 5. Deploying from GitHub to Streamlit Community Cloud

1. Create a new GitHub repository and push this folder's contents to it
   (keep the folder structure exactly as-is — `app.py` at the repo root,
   `pages/` and `data/` as subfolders):
   ```bash
   git init
   git add .
   git commit -m "Employee attrition intelligence dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, and click **"New app"**.
3. Select your repository, branch `main`, and set the main file path to
   `app.py`.
4. **Open "Advanced settings" before clicking Deploy**, and set the Python
   version to **3.12** (see the troubleshooting note below for why this
   matters).
5. Click **Deploy**. Streamlit Cloud installs `requirements.txt`
   automatically and serves the multi-page app — every file in `pages/`
   becomes a sidebar page automatically.
6. To update the dashboard later, just push new commits to `main`; the app
   redeploys automatically.

### Troubleshooting: deploy stuck on "Preparing metadata (pyproject.toml)" / building pandas from source

This means pip couldn't find a pre-built wheel for one of the packages on
the Python version Cloud assigned your app, so it's compiling it from
source — which can take a very long time or fail outright.

- This project does **not** rely on a `runtime.txt` file to set the Python
  version — as of mid-2026, Streamlit Community Cloud has a known bug where
  `runtime.txt` is silently ignored, so it's not included here to avoid
  false confidence.
- The Python version is set via the **"Advanced settings" dropdown** on the
  deploy screen (see step 4 above), and **cannot be changed after
  deploying** — you have to delete the app and redeploy to change it.
- If you already deployed without setting this: go to **Manage app → ⋮ →
  Delete app**, then create it again from scratch, opening **Advanced
  settings** this time and explicitly selecting **Python 3.12** (which has
  solid pre-built wheel support for every package this app uses).
- `requirements.txt` already uses flexible version ranges (not exact pins)
  so pip can pick whichever specific version has a wheel for your assigned
  Python version — if a stuck build still happens, check the Python version
  shown at the top of the deploy log first.

## 6. Project structure

```
.
├── app.py                                  # Executive Overview (home page)
├── pages/
│   ├── 01_Overall_Data_Analysis.py
│   ├── 02_Classification_Analysis.py
│   ├── 03_Clustering_Analysis.py
│   ├── 04_Regression_Analysis.py
│   ├── 05_Deep_Drilldown.py
│   ├── 06_Retention_Playbook.py
│   ├── 07_Persona_Analysis.py
│   ├── 08_Predictive_Analysis.py
│   └── 09_Data_Scope_and_Assumptions.py
├── utils.py                                # Shared data loading, feature engineering, models
├── data/
│   └── EA.csv                              # Source dataset
├── requirements.txt
├── .streamlit/
│   └── config.toml                         # Light theme (also enforced via CSS injection so it works without this file)
├── .gitignore
└── README.md
```

## 7. Extending the dashboard

- **Swap in real complaint-ticket data**: replace the `ComplaintRiskLevel`
  proxy logic in `utils.py` with an actual join to your ticketing system.
- **Add a leave-type field**: once available, filter `PossibleLeavePattern`
  and the classification model training set to exclude approved-leave
  periods entirely, rather than just flagging them.
- **Add historical snapshots**: if you start exporting this CSV monthly,
  the Executive Overview page can be extended with a true attrition-rate
  trend line instead of a single current-period figure.
- **Add customer data**: join a customer table on account-owner /
  department to unlock the customer-attrition questions in the original
  requirements doc.
