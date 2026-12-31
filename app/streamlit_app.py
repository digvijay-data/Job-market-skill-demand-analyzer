"""Streamlit dashboard: Job Market Skill Demand Analyzer (India).

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from real_market import render as render_real_market  # noqa: E402

from skill_demand import analysis  # noqa: E402
from skill_demand.preprocess import skill_matrix  # noqa: E402
from skill_demand.recommender import recommend_skills, role_fit, role_profiles  # noqa: E402
from skill_demand.skills import CATEGORIES, extract_skills  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, RED, GREY = "#257de0", "#ec4647", "#bdbdbd"

st.set_page_config(page_title="Job Market Skill Demand Analyzer", layout="wide")

page = st.sidebar.radio("Data", ["Real postings", "Simulated market"],
                        help="Real: counts from 94,000 Indian postings. Simulated: a market with known answers, "
                             "used to test the salary and skill-extraction methods.")
if page == "Real postings":
    render_real_market()
    st.stop()


@st.cache_resource(show_spinner="Building dataset and models (first run only)...")
def load():
    if not (PROCESSED / "postings_clean.csv").exists():
        from skill_demand.pipeline import run
        run(ROOT / "data/raw/job_postings.csv", PROCESSED, ROOT / "reports/figures", verbose=False)
    df = pd.read_csv(PROCESSED / "postings_clean.csv", parse_dates=["posted_date", "month"])
    df["skills"] = df["skills"].fillna("")
    X = skill_matrix(df)
    X = X.loc[:, X.sum() > 0]
    trends = pd.read_csv(PROCESSED / "skill_trends.csv", index_col=0)
    prem = pd.read_csv(PROCESSED / "salary_premium.csv", index_col=0)
    model = joblib.load(PROCESSED / "salary_model.joblib")
    return df, X, trends, prem, model


df, X, trends_all, prem, model = load()


def tidy(fig, height=420):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      font=dict(size=13), hoverlabel=dict(bgcolor="white"), legend_title_text="")
    fig.update_xaxes(showgrid=True, gridcolor="#eee", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eee", zeroline=False)
    return fig


# ---------------- sidebar filters ----------------
st.sidebar.header("Filters")
roles = sorted(df["role"].unique())
cities = sorted(df["city"].unique())
f_roles = st.sidebar.multiselect("Role", roles, default=[])
f_cities = st.sidebar.multiselect("City", cities, default=[])
f_ctype = st.sidebar.multiselect("Company type", sorted(df["company_type"].unique()), default=[])
exp_lo, exp_hi = st.sidebar.slider("Min. experience (years)", 0, int(df["exp_min"].max()), (0, int(df["exp_min"].max())))
d0, d1 = df["posted_date"].min().date(), df["posted_date"].max().date()
dates = st.sidebar.date_input("Posted between", (d0, d1), min_value=d0, max_value=d1)

mask = df["exp_min"].between(exp_lo, exp_hi)
if f_roles:
    mask &= df["role"].isin(f_roles)
if f_cities:
    mask &= df["city"].isin(f_cities)
if f_ctype:
    mask &= df["company_type"].isin(f_ctype)
if isinstance(dates, tuple) and len(dates) == 2:
    mask &= df["posted_date"].dt.date.between(*dates)
d, Xd = df[mask], X[mask]
st.sidebar.caption(f"{len(d):,} of {len(df):,} postings selected")
st.sidebar.markdown("---")
st.sidebar.caption("Data: calibrated synthetic postings (Jan 2024 - Dec 2025). See README for methodology.")

# ---------------- header + KPIs ----------------
st.title("Simulated market: testing the methods")
st.caption("12,000 generated postings with known skill effects. Use the real postings page for market facts.")

if d.empty:
    st.warning("No postings match these filters.")
    st.stop()

demand = analysis.skill_demand(Xd)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Postings", f"{len(d):,}")
k2.metric("Median salary", f"₹{d['salary_mid_lpa'].median():.1f} LPA")
k3.metric("Skills per posting", f"{d['n_skills'].mean():.1f}")
k4.metric("Most demanded skill", f"{demand.index[0]} ({demand.iloc[0]:.0%})")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Skill demand", "Trends", "Salary", "Skill gap advisor", "Explore postings"])

# ---------------- tab 1: demand ----------------
with tab1:
    c1, c2 = st.columns([3, 2])
    with c1:
        n = st.slider("Show top N skills", 10, 40, 20)
        top = (demand.head(n) * 100).rename("pct").reset_index().rename(columns={"index": "skill"})
        top["category"] = top["skill"].map(CATEGORIES)
        fig = px.bar(top[::-1], x="pct", y="skill", orientation="h", color_discrete_sequence=[BLUE],
                     hover_data={"category": True, "pct": ":.1f"},
                     labels={"pct": "% of postings", "skill": ""}, title="Most-demanded skills")
        st.plotly_chart(tidy(fig, 30 * n + 80), use_container_width=True)
    with c2:
        cat = (Xd.T.groupby(pd.Series(CATEGORIES)).max().T.mean() * 100).sort_values()
        fig = px.bar(x=cat.values, y=cat.index, orientation="h", color_discrete_sequence=[BLUE],
                     labels={"x": "% of postings needing >=1 skill", "y": ""}, title="By skill category")
        st.plotly_chart(tidy(fig, 360), use_container_width=True)
        st.markdown("**Skills most often asked for together** (lift > 1 = more than chance)")
        st.dataframe(analysis.top_pairs(Xd, k=10).round(2), hide_index=True, use_container_width=True)

    st.subheader("Skill fingerprint by role")
    prof = role_profiles(d, Xd)
    top_sk = prof.mean(axis=1).sort_values(ascending=False).index[:20]
    fig = px.imshow((prof.loc[top_sk] * 100).round(0), color_continuous_scale="Blues", aspect="auto",
                    labels=dict(color="% of postings"), text_auto=True)
    st.plotly_chart(tidy(fig, 620), use_container_width=True)

# ---------------- tab 2: trends ----------------
with tab2:
    ms = analysis.monthly_share(d, Xd)
    default = [s for s in ["Generative AI", "LLMs", "Databricks", "Hadoop"] if s in ms.columns]
    pick = st.multiselect("Skills to compare (max 8)", list(ms.columns), default=default, max_selections=8)
    smooth = st.checkbox("3-month rolling average", value=True)
    if pick:
        data = ms[pick].rolling(3 if smooth else 1, min_periods=1).mean() * 100
        fig = go.Figure()
        for i, s in enumerate(pick):
            fig.add_trace(go.Scatter(x=data.index, y=data[s], name=s, mode="lines",
                                     line=dict(color=SERIES[i], width=2.5),
                                     hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra>" + s + "</extra>"))
        fig.update_layout(title="Share of postings mentioning each skill", yaxis_title="% of postings",
                          hovermode="x unified")
        st.plotly_chart(tidy(fig, 440), use_container_width=True)

    tr = analysis.skill_trends(d, Xd) if len(d) > 500 else trends_all
    c1, c2 = st.columns(2)
    cols = ["early_share", "late_share", "change_pp", "segment"]
    fmt = {"early_share": "{:.1%}", "late_share": "{:.1%}", "change_pp": "{:+.1f} pp"}
    c1.markdown("**Fastest-rising skills** (first 6 vs last 6 months)")
    c1.dataframe(tr.nlargest(12, "change_pp")[cols].style.format(fmt), use_container_width=True)
    c2.markdown("**Fastest-falling skills**")
    c2.dataframe(tr.nsmallest(12, "change_pp")[cols].style.format(fmt), use_container_width=True)

    fig = px.scatter(tr.reset_index(names="skill"), x="overall_share", y="change_pp", color="segment",
                     hover_name="skill", log_x=True, color_discrete_sequence=SERIES,
                     labels={"overall_share": "Overall demand (share, log)", "change_pp": "Change in share (pp)"},
                     title="Demand vs momentum")
    fig.update_traces(marker=dict(size=10, line=dict(width=1.5, color="white")))
    st.plotly_chart(tidy(fig, 480), use_container_width=True)

# ---------------- tab 3: salary ----------------
with tab3:
    c1, c2 = st.columns(2)
    for col, by in ((c1, "role"), (c2, "city")):
        s = analysis.salary_summary(d, by).dropna().sort_values("median_lpa")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=s.index, x=s["p75_lpa"] - s["p25_lpa"], base=s["p25_lpa"], orientation="h",
                             marker_color="#9dc8f7", name="25th-75th pct", hovertemplate="%{base:.1f} - %{x:.1f}<extra></extra>"))
        fig.add_trace(go.Scatter(y=s.index, x=s["median_lpa"], mode="markers", name="Median",
                                 marker=dict(color=BLUE, size=11, line=dict(color="white", width=2)),
                                 hovertemplate="Median ₹%{x:.1f} LPA<extra></extra>"))
        fig.update_layout(title=f"Salary by {by} (LPA)", xaxis_title="LPA", barmode="overlay")
        col.plotly_chart(tidy(fig, 420), use_container_width=True)

    st.subheader("Salary premium per skill")
    st.caption("Hedonic regression on the full dataset: % change in salary from listing the skill, "
               "holding role, city, company type and experience constant. Bars = 95% confidence interval.")
    p = prem.sort_values("premium_pct").reset_index(names="skill")
    p["color"] = p["premium_pct"].map(lambda v: "Positive" if v > 0 else "Negative")
    fig = px.bar(p, x="premium_pct", y="skill", orientation="h", color="color",
                 color_discrete_map={"Positive": BLUE, "Negative": RED},
                 error_x=p["ci_high_pct"] - p["premium_pct"], error_x_minus=p["premium_pct"] - p["ci_low_pct"],
                 hover_data={"n_postings": True, "color": False},
                 labels={"premium_pct": "Salary premium (%)", "skill": ""})
    fig.update_layout(showlegend=False)
    st.plotly_chart(tidy(fig, max(500, 18 * len(p))), use_container_width=True)

    sel = d[d["salary_disclosed"]]
    fig = px.box(sel, x="seniority", y="salary_mid_lpa", color_discrete_sequence=[BLUE],
                 category_orders={"seniority": ["Fresher (0-1)", "Junior (2-4)", "Mid (5-8)", "Senior (9+)"]},
                 labels={"salary_mid_lpa": "Salary midpoint (LPA)", "seniority": ""}, title="Salary by seniority")
    st.plotly_chart(tidy(fig, 400), use_container_width=True)

# ---------------- tab 4: skill gap advisor ----------------
with tab4:
    st.markdown("Tell the advisor what you know. It scores how well you fit each role, "
                "what to learn next, and estimates your salary before and after.")
    c1, c2 = st.columns([2, 1])
    with c1:
        mode = st.radio("Input", ["Pick skills", "Paste resume / skills text"], horizontal=True)
        if mode == "Pick skills":
            my = st.multiselect("Your skills", sorted(X.columns), default=["Python", "SQL", "Excel", "Power BI", "Statistics"])
        else:
            txt = st.text_area("Paste text", "B.Tech Food Technology. Worked with Python, pandas, SQL, PowerBI dashboards, "
                                             "MS Excel and statistical analysis for quality control.")
            my = [s for s in extract_skills(txt) if s in X.columns]
            st.write("Detected:", ", ".join(my) or "nothing yet")
    with c2:
        target = st.selectbox("Target role", roles, index=roles.index("Data Scientist") if "Data Scientist" in roles else 0)
        city = st.selectbox("City", cities, index=cities.index("Bengaluru") if "Bengaluru" in cities else 0)
        ctype = st.selectbox("Company type", sorted(df["company_type"].unique()), index=0)
        exp = st.number_input("Years of experience", 0, 20, 1)

    profiles_all = role_profiles(df, X)
    fit = role_fit(my, profiles_all)
    recs = recommend_skills(my, target, profiles_all, trends_all, prem, k=8)

    a, b = st.columns([1, 1])
    with a:
        st.markdown("**Role fit** (demand-weighted coverage of each role's top-12 skills)")
        fig = px.bar(fit[::-1], x="fit_score", y="role", orientation="h", color_discrete_sequence=[BLUE],
                     range_x=[0, 100], hover_data=["matched", "missing_core"],
                     labels={"fit_score": "Fit score (0-100)", "role": ""})
        st.plotly_chart(tidy(fig, 380), use_container_width=True)
    with b:
        st.markdown(f"**What to learn next for {target}**")
        st.dataframe(recs[["skill", "score", "why"]], hide_index=True, use_container_width=True, height=330)

    if not recs.empty:
        now = model.predict_profile(target, city, ctype, exp, my)
        add3 = list(recs["skill"].head(3))
        after = model.predict_profile(target, city, ctype, exp, my + add3)
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated salary today", f"₹{now:.1f} LPA")
        m2.metric(f"After adding {', '.join(add3)}", f"₹{after:.1f} LPA", f"{(after / now - 1):+.0%}")
        m3.metric("Fit for target role", f"{fit.set_index('role').loc[target, 'fit_score']:.0f} / 100")
        st.caption("Estimates come from the salary model trained on the dataset; treat them as directional.")

# ---------------- tab 5: explore ----------------
with tab5:
    q = st.text_input("Search descriptions (e.g. 'LangChain', 'Snowflake', 'immediate joiner')")
    view = d if not q else d[d["description"].str.contains(q, case=False, regex=False)]
    st.caption(f"{len(view):,} postings")
    view = view.assign(posted_date=view["posted_date"].dt.date)
    st.dataframe(view[["posted_date", "job_title", "role", "city", "company_type", "exp_min", "exp_max",
                       "salary_min_lpa", "salary_max_lpa", "skills", "description"]].head(500),
                 hide_index=True, use_container_width=True, height=520)
    st.download_button("Download filtered postings (CSV)", view.to_csv(index=False).encode(),
                       "filtered_postings.csv", "text/csv")
