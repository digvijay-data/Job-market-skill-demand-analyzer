"""Static matplotlib figures for the README / reports (light theme)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# validated categorical order + sequential blue ramp + diverging pair
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, RED, NEUTRAL = "#257de0", "#ec4647", "#bdbdbd"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "text.color": TEXT,
    })


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def top_skills(demand: pd.Series, path: Path, n: int = 20):
    _style()
    d = demand.head(n)[::-1] * 100
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(d.index, d.values, color=BLUE, height=0.7, edgecolor="white", linewidth=1)
    for y, v in enumerate(d.values):
        ax.text(v + 0.6, y, f"{v:.0f}%", va="center", fontsize=9, color=TEXT_2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of postings mentioning the skill")
    ax.set_title(f"Top {n} most-demanded skills, India tech jobs 2024-25")
    _save(fig, path)


def trend_lines(ms: pd.DataFrame, skills: list[str], path: Path, title: str):
    _style()
    fig, ax = plt.subplots(figsize=(9, 5))
    sm = ms[skills].rolling(3, min_periods=1).mean() * 100
    ends = []
    for i, s in enumerate(skills):
        ax.plot(sm.index, sm[s], color=SERIES[i], lw=2)
        ends.append([sm[s].iloc[-1], s, SERIES[i]])
    # direct labels at line ends, nudged apart to avoid collisions
    ends.sort()
    min_gap = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.045
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + min_gap)
    for y, s, c in ends:
        ax.text(sm.index[-1] + pd.Timedelta(days=12), y, s, color=TEXT, va="center", fontsize=9.5)
        ax.plot([sm.index[-1] + pd.Timedelta(days=3)], [y], marker="s", color=c, ms=6)
    ax.set_ylabel("% of postings (3-month rolling)")
    ax.set_title(title)
    ax.set_xlim(sm.index[0], sm.index[-1] + pd.Timedelta(days=110))
    _save(fig, path)


def premium_bars(prem: pd.DataFrame, path: Path, n_each: int = 10):
    _style()
    p = pd.concat([prem.head(n_each), prem.tail(5)]).drop_duplicates()
    p = p.sort_values("premium_pct")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    colors = [BLUE if v > 0 else RED for v in p["premium_pct"]]
    ax.barh(p.index, p["premium_pct"], color=colors, height=0.65, edgecolor="white", linewidth=1)
    ax.errorbar(p["premium_pct"], np.arange(len(p)),
                xerr=[p["premium_pct"] - p["ci_low_pct"], p["ci_high_pct"] - p["premium_pct"]],
                fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=2)
    ax.axvline(0, color=TEXT_2, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Salary premium vs. same role/city/company/experience without the skill (%)")
    ax.set_title("Which skills pay more? (hedonic regression, 95% CI)")
    _save(fig, path)


def role_heatmap(profiles: pd.DataFrame, path: Path, n: int = 22):
    _style()
    top = profiles.mean(axis=1).sort_values(ascending=False).index[:n]
    P = profiles.loc[top] * 100
    fig, ax = plt.subplots(figsize=(11, 7.5))
    im = ax.imshow(P.values, cmap=SEQ, aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(P.shape[1]), P.columns, rotation=35, ha="right")
    ax.set_yticks(range(P.shape[0]), P.index)
    ax.grid(False)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j]
            if v >= 15:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 55 else TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("% of the role's postings", color=TEXT_2)
    cb.outline.set_visible(False)
    ax.set_title("Skill fingerprint of each role")
    _save(fig, path)


def salary_by_group(summary: pd.DataFrame, path: Path, title: str):
    _style()
    s = summary.sort_values("median_lpa")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(s) + 1.5))
    y = np.arange(len(s))
    ax.hlines(y, s["p25_lpa"], s["p75_lpa"], color="#9dc8f7", lw=8)
    ax.plot(s["median_lpa"], y, "o", color=BLUE, ms=9, markeredgecolor="white", markeredgewidth=2)
    for yi, (m, hi) in enumerate(zip(s["median_lpa"], s["p75_lpa"])):
        ax.text(hi + 0.4, yi, f"₹{m:.1f} L", va="center", fontsize=9, color=TEXT_2)
    ax.set_yticks(y, s.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Salary midpoint, LPA (dot = median, bar = 25th-75th percentile)")
    ax.set_title(title)
    _save(fig, path)


def growth_scatter(trends: pd.DataFrame, path: Path, n_up: int = 7, n_down: int = 5):
    """Overall demand (x) vs change in share in percentage points (y)."""
    _style()
    t = trends.copy()
    fig, ax = plt.subplots(figsize=(9, 6))
    up, down = t.nlargest(n_up, "change_pp"), t.nsmallest(n_down, "change_pp")
    rest = t.drop(up.index.union(down.index))
    ax.scatter(rest["overall_share"] * 100, rest["change_pp"], s=30, color=NEUTRAL,
               edgecolor="white", linewidth=1.2, zorder=2)
    ax.scatter(up["overall_share"] * 100, up["change_pp"], s=55, color=BLUE,
               edgecolor="white", linewidth=1.5, zorder=3)
    ax.scatter(down["overall_share"] * 100, down["change_pp"], s=55, color=RED,
               edgecolor="white", linewidth=1.5, zorder=3)
    ax.axhline(0, color=TEXT_2, lw=1)
    # hand-tuned offsets for the GenAI cluster, which sits in one tight spot
    offsets = {"Vector Databases": (-8, 2, "right"), "Prompt Engineering": (4, -15, "left"),
               "LangChain": (6, 5, "left"), "RAG": (6, 5, "left"),
               "Communication": (6, 6, "left"), "Excel": (-8, -13, "right")}
    for s, r in pd.concat([up, down]).iterrows():
        dx, dy, ha = offsets.get(s, (6, 6 if r.change_pp >= 0 else -13, "left"))
        ax.annotate(s, (r.overall_share * 100, r.change_pp), xytext=(dx, dy), ha=ha,
                    textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1%", "2%", "5%", "10%", "20%", "50%"])
    ax.set_xlabel("Overall demand (% of postings, log scale)")
    ax.set_ylabel("Change in share, first 6 vs last 6 months (pp)")
    ax.set_title("Demand vs momentum: biggest risers (blue) and fallers (red)")
    _save(fig, path)
