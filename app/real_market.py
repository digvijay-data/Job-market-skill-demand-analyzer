"""Dashboard page built on real Indian job postings (counts in data/real)."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from skill_demand import real_data
from skill_demand.skills import extract_skills

BLUE, RED, GREY = "#257de0", "#ec4647", "#bdbdbd"
COLORS = {"Rising": BLUE, "Falling": RED, "No clear change": GREY}


@st.cache_data
def load_real():
    return real_data.load()


def _tidy(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      font=dict(size=13), legend_title_text="")
    fig.update_xaxes(showgrid=True, gridcolor="#eee", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def render() -> None:
    data = load_real()
    meta, trends = data["meta"], data["trends"]
    roles = sorted(data["base"]["role"].unique())
    cities = [c for c in sorted(data["base"]["city"].unique()) if c != "Other or not stated"]

    st.title("What Indian employers ask data people for")
    st.caption(f"{meta['after_removing_reposts']:,} real job postings from {meta['companies']:,} companies, "
               "January 2023 to June 2025, after removing monthly reposts.")
    demand_tab, trend_tab, learn_tab, about_tab = st.tabs(
        ["In demand now", "What changed", "What should I learn?", "About the data"])

    with demand_tab:
        a, b = st.columns(2)
        pick_roles = a.multiselect("Role", roles, placeholder="All roles")
        pick_cities = b.multiselect("City", cities, placeholder="All of India")
        share, n = real_data.demand(data, pick_roles, pick_cities)
        if n < 100:
            st.warning(f"Only {n} postings match. Shares this thin are not reliable, so pick a wider group.")
        else:
            top = share.head(20)[::-1] * 100
            fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=BLUE,
                                   text=[f"{v:.0f}%" for v in top.values], textposition="outside"))
            fig.update_layout(title="Share of postings asking for each skill", xaxis_title="% of postings")
            st.plotly_chart(_tidy(fig, 620), use_container_width=True)
            st.caption(f"{n:,} postings, July 2024 to June 2025.")

    with trend_tab:
        st.markdown("First half of 2023 against first half of 2025. Each role is compared with itself, because the "
                    "mix of roles collected changed a lot. Lines show the 95% range.")
        shown = trends[trends["direction"] != "No clear change"] if st.toggle("Clear changes only", True) else trends
        t = shown.sort_values("change_pp").reset_index()
        fig = px.scatter(t, x="change_pp", y="skill", color="direction", color_discrete_map=COLORS,
                         error_x=t["high_pp"] - t["change_pp"], error_x_minus=t["change_pp"] - t["low_pp"],
                         labels={"change_pp": "Change in share of postings (percentage points)", "skill": ""})
        fig.update_traces(marker_size=9)
        fig.update_yaxes(categoryorder="array", categoryarray=t["skill"])
        fig.add_vline(x=0, line_color="#888", line_width=1)
        st.plotly_chart(_tidy(fig, max(420, 19 * len(t))), use_container_width=True)
        g = (data["genai"]["genai_titles"] / data["genai"]["postings"] * 100).reset_index(name="pct")
        fig = px.bar(g, x="quarter", y="pct", color_discrete_sequence=[BLUE],
                     labels={"pct": "% of postings", "quarter": ""},
                     title="Postings with GenAI, LLM or agentic in the job title")
        st.plotly_chart(_tidy(fig, 320), use_container_width=True)

    with learn_tab:
        a, b = st.columns([1, 2])
        role = a.selectbox("Role you want", roles, index=roles.index("Data Analyst"))
        text = b.text_area("Paste your skills or resume", "Python, pandas, SQL, MS Excel, statistics", height=100)
        listed = {s.lower() for s in extract_skills(text)}
        names = data["skills"]["skill"].unique()
        known = [s for s in names if s.lower() in listed]
        st.write("Skills found:", ", ".join(sorted(known)) or "none yet")
        st.metric(f"Coverage of the 12 skills asked for most in {role} jobs",
                  f"{real_data.coverage(data, known, role):.0f}%")
        table = real_data.learn_next(data, known, role)
        table["share_of_postings"] = (table["share_of_postings"] * 100).round(1)
        st.dataframe(table.rename(columns={"skill": "Learn next", "share_of_postings": "% of postings asking",
                                           "trend": "Since 2023"}), hide_index=True, use_container_width=True)
        st.caption("Ordered by how often employers ask. This shows demand, not a promise of a job or a raise.")

    with about_tab:
        st.markdown(f"""
- **Source:** job postings from Google search results, collected by Luke Barousse for his public SQL course.
  {meta['collected']:,} were in India; {meta['after_removing_reposts']:,} remain after reposts are removed.
- **Roles covered:** data, analytics, cloud and some software jobs. It is not the whole Indian job market.
- **Skills** were tagged by the source. It has no tags for LLMs, RAG or LangChain, so GenAI demand is
  measured from job titles instead. {1 - meta['with_skills'] / meta['after_removing_reposts']:.0%} of postings have
  no tags and are left out of the shares.
- **Salary:** only {meta['with_yearly_salary']} postings show a yearly figure, in US dollars, and they lean to
  multinational employers. That is too few to price single skills.
""")
        st.dataframe(data["salary"], use_container_width=True)
