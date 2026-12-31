# Job Market Skill Demand Analyzer (India)

**What do Indian tech employers actually ask for, which skills are rising or falling, and which ones pay more?**

Answers come from **94,291 real Indian job postings** by 20,911 companies, January 2023 to June 2025. The dashboard shows what employers ask for by role and city, what has really changed since 2023, and which skill to learn next for the job you want. A second, simulated market with known answers is used to test the salary and text-extraction methods.

![Python](https://img.shields.io/badge/Python-3.12%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red) ![Tests](https://img.shields.io/badge/tests-29%20passing-brightgreen) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://job-market-skill-demand-analyzer.streamlit.app) **Live demo:** https://job-market-skill-demand-analyzer.streamlit.app *(deploy steps below)*

![Demo: clicking through the dashboard](reports/screenshots/demo.gif)

---

## The business problem

Hiring and upskilling decisions in Indian tech are mostly made on gut feel and LinkedIn anecdotes:

* **Job seekers and students** don't know which skills to learn next, or whether a course will actually pay off.
* **Training companies and colleges** design syllabi that lag the market by a year or more.
* **Recruiters and HR teams** struggle to benchmark salaries and write realistic job descriptions.

The raw signal exists (thousands of job postings every month), but it is unstructured free text with messy titles and hidden salaries.

## How this project solves it

1. **Structures the text.** NLP extracts 65 canonical skills from free-text descriptions and maps 48 messy job titles to 10 role families.
2. **Measures demand and momentum.** It shows which skills are asked for, by which roles and cities, and which are rising or falling month by month.
3. **Prices each skill.** A hedonic regression separates the pay effect of a skill from role, city, company type and seniority.
4. **Turns it into advice.** A salary model plus a skill-gap advisor tells a person how well they fit each role, what to learn next, and the expected salary impact.

**Final output:** an interactive dashboard, an analysis notebook, ready-to-use CSV tables (`data/processed/`) and charts (`reports/figures/`).

---

## What 94,291 real postings say

![What changed since 2023](reports/screenshots/real_trends.png)

| # | Finding | Numbers |
|---|---------|---------|
| 1 | **SQL and Python are still the base of every data job.** | 62% and 61% of postings, July 2024 to June 2025 |
| 2 | **Cloud data platforms are the clearest winners.** | Since early 2023: Azure 26% → 33%, Databricks 12% → 18%, GCP 10% → 16%, Snowflake 11% → 16% |
| 3 | **R and Hadoop are fading.** | R 16% → 10%, Hadoop 17% → 12%, Java 17% → 12% |
| 4 | **For analysts, Power BI is catching up with Tableau.** | Power BI 12% → 15% while Tableau went 18% → 15%, all roles |
| 5 | **GenAI jobs went from nothing to a real but small niche.** | GenAI, LLM or agentic in the job title: 0.02% in Q1 2023, 1.2% in Q2 2025 |
| 6 | **Most Indian postings hide pay.** | 953 of 94,291 show a yearly salary, too few to price single skills |

Shares are of the 83,990 postings that list skills. Every change listed above is clear of zero in a 95% interval that resamples whole companies.

| In demand now, by role and city | What should I learn next? |
|---|---|
| ![Demand](reports/screenshots/real_demand.png) | ![Advisor](reports/screenshots/real_advisor.png) |

**Two traps this avoids**

- **Reposts.** 16% of the 112,904 collected rows are the same company, title and place posted again in the same month. One is kept.
- **A changing mix.** Data Scientist jobs fell from 26% to 10% of what was collected, which on its own makes every ML skill look as if it were dying. Each role is compared with itself, then averaged with fixed weights. A test proves that a pure change of mix gives a trend of zero.

**What to keep in mind.** The postings cover data, analytics, cloud and some software jobs found through Google, not the whole market. The source tags about 4% fewer skills per posting in 2025 than in 2023, so small falls (Python, SQL) may be partly that. It has no tags for LLMs, RAG or LangChain, which is why finding 5 uses job titles.

**Source:** job postings collected by [Luke Barousse](https://www.lukebarousse.com/sql-de) for his public SQL course. The raw 390 MB is not copied here, only counts in [`data/real/`](data/real). Rebuild them with `python -m skill_demand.real_data --download ~/job_postings` (about 10 seconds after the download).

---

## The simulated market: testing the methods

Real postings rarely show pay, so the salary regression, the salary model and the text extraction are tested on 12,000 generated postings where the right answers are known. **The numbers in this section describe the simulation, not India.**

12,000 postings · 10 role families · 9 locations · Jan 2024 to Dec 2025

| # | Result on simulated data | Evidence |
|---|---------|----------|
| 1 | **SQL (60%) and Python (57%) are table stakes** across every data role. | `skill_demand.csv` |
| 2 | **GenAI is the fastest-moving segment.** "Generative AI" went from 3.8% to 19.6% of all tech postings, LLMs from 3.5% to 14.3%. RAG, LangChain and vector databases went from under 1% to about 6% each. | `skill_trends.csv` |
| 3 | **The modern data stack is replacing Hadoop.** dbt (+97%), Databricks (+38%) and Snowflake (+34%) are up; Hadoop is down 64%. PyTorch (+72%) is overtaking TensorFlow (-22%). | `skill_trends.csv` |
| 4 | **Skills that pay**, holding role, city, company type and experience constant: LLMs **+13.8%**, Generative AI **+10.6%**, LangChain +9.1%, MLOps +8.7%, Golang +8.3%, Spark +8.1%, Databricks +7.5%, Kubernetes +7.4%. Excel carries a 4.6% discount. | `salary_premium.csv` |
| 5 | **Naive salary gaps mislead.** Postings mentioning Generative AI pay 84% more on the surface, but only ~11% of that is the skill itself; the rest is role and seniority. | notebook §6 |
| 6 | **Bengaluru leads on pay** (median ₹11.2 LPA), followed by Hyderabad and Mumbai; GenAI Engineers have the highest median (₹21 LPA). | `salary_by_role.csv`, `salary_by_city.csv` |

<p float="left">
  <img src="reports/figures/genai_trend.png" width="49%" />
  <img src="reports/figures/data_stack_trend.png" width="49%" />
</p>
<p float="left">
  <img src="reports/figures/salary_premium.png" width="49%" />
  <img src="reports/figures/demand_vs_growth.png" width="49%" />
</p>

![Skill fingerprint by role](reports/figures/role_skill_heatmap.png)

---

## Architecture and workflow

```mermaid
flowchart LR
    A[Raw job postings CSV<br/>title, city, salary band,<br/>free-text description] --> B[preprocess.py<br/>title normalisation<br/>salary midpoint, seniority]
    B --> C[skills.py<br/>regex NLP skill extraction<br/>65 skills, 150+ aliases]
    C --> D[(Skill matrix<br/>postings x skills)]
    D --> E[analysis.py<br/>demand, trends,<br/>co-occurrence lift]
    D --> F[analysis.py<br/>hedonic salary<br/>premium regression]
    D --> G[model.py<br/>salary prediction<br/>Ridge vs GBM, out-of-time test]
    E --> H[recommender.py<br/>role fit + skill-gap advice]
    F --> H
    G --> H
    E --> I[data/processed/*.csv<br/>reports/figures/*.png<br/>metrics.json]
    F --> I
    G --> I
    H --> J[Streamlit dashboard<br/>app/streamlit_app.py]
    I --> J
```

`python -m skill_demand.pipeline` runs every step from raw CSV to tables, figures, metrics and the saved model; the dashboard reads those outputs (and builds them on first launch if they are missing).

## What's inside

| Component | What it does |
|-----------|--------------|
| **Skill extraction (NLP)** | 65-skill taxonomy with 150+ aliases (`PowerBI`, `sklearn`, `k8s`, `pyspark`, `retrieval-augmented generation`). Custom regex boundaries handle `C++`, `CI/CD`, `Node.js`, and avoid false hits like "R" in "R&D" or "rag" in "drag". **97.9% precision, 99.9% recall** against ground truth. |
| **Title normalisation** | Maps 48 messy title variants ("SDE II - Backend", "MERN Stack Developer", "Applied AI Engineer (LLM)") to 10 role families. |
| **Trend analysis** | Monthly share per skill, first-6 vs last-6 month growth, linear slope, and a Hot / Emerging / Established / Declining / Niche segmentation. |
| **Co-occurrence** | Lift between skill pairs (JavaScript + Node.js lift 7.3, GenAI + LLMs 6.0, ETL + Data Modeling 5.1). |
| **Salary premium model** | Hedonic OLS regression on log salary with controls and 95% confidence intervals (R² = 0.91). |
| **Salary prediction** | Ridge vs. gradient boosting with **out-of-time validation** (train Jan 2024 to Jun 2025, test Jul to Dec 2025). |
| **Skill-gap advisor** | Role-fit score plus ranked "learn next" skills, scored on demand in the target role, growth and salary premium, with estimated salary before and after. Accepts a pasted resume. |
| **Dashboard** | Streamlit + Plotly with filters for role, city, company type, experience and date. Five tabs: demand, trends, salary, advisor, postings explorer with CSV export. |

### Salary model results (out-of-time test set, 2,276 postings)

| Model | MAE (₹ LPA) | MAPE | R² |
|-------|------------:|-----:|---:|
| Baseline: role median | 3.94 | 28.7% | 0.40 |
| **Ridge (selected)** | **1.79** | **13.3%** | **0.88** |
| HistGradientBoosting | 1.85 | 13.6% | 0.87 |

The linear model wins narrowly because log-salary is close to additive in these drivers, so the simpler and more explainable model is kept. Experience and role are the strongest drivers, then company type; LLM and GenAI skills are the most important individual skills.

---

## Dashboard screenshots

These show the simulated market page. All are of the real Streamlit app running locally (`streamlit run app/streamlit_app.py`).

**1. Skill demand:** KPIs, top skills, skill categories and the skill pairs employers ask for together.
![Skill demand tab](reports/screenshots/dashboard_demand.png)

**2. Skill fingerprint by role:** what share of each role's postings ask for each skill.
![Role heatmap](reports/screenshots/dashboard_role_heatmap.png)

**3. Trends:** compare any skills month by month and see the fastest risers and fallers.
![Trends tab](reports/screenshots/dashboard_trends.png)

**4. Salary:** pay by role and city, and the salary premium per skill with 95% confidence intervals.
![Salary tab](reports/screenshots/dashboard_salary.png)

**5. Skill-gap advisor:** pick your skills and a target role to get your fit score for every role and a ranked list of skills to learn next.
![Skill-gap advisor](reports/screenshots/dashboard_advisor.png)

**6. Advisor with a pasted resume:** skills are detected from free text, and the app estimates salary today and after learning the top 3 recommended skills.
![Advisor with resume text](reports/screenshots/dashboard_advisor_resume.png)

**7. Explore postings:** full-text search over postings, with filters and CSV download.
![Explore postings](reports/screenshots/dashboard_explore.png)

---

## Quick start

```bash
git clone https://github.com/digvijay-data/job-market-skill-demand-analyzer.git
cd job-market-skill-demand-analyzer
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m skill_demand.pipeline          # clean data, run analysis, train model, draw figures (~30 s)
streamlit run app/streamlit_app.py       # open the dashboard
pytest                                   # run the test suite
```

`pip install -r requirements.txt` installs the package in editable mode, so `python -m skill_demand.pipeline` works from the repo root. Use `make all` as a shortcut on macOS or Linux.

### Run the tests

```bash
pytest -q          # 29 tests: skill extraction, title rules, data checks, analysis, model, recommender, dashboard
```

The tests check, for example, that "R&D" is not read as the R language, that the regression recovers the known salary premiums, that the salary model beats the baseline, and that every dashboard tab renders without errors. GitHub Actions runs the pipeline and the tests on every push.

### Sample dataset

`data/sample/job_postings_sample.csv` holds 200 postings for a quick look without opening the full 12,000-row file in `data/raw/`.

### Use it on real data

The pipeline only needs these columns, which any job-board scrape or export can provide:

`job_id, posted_date, job_title, company_type, city, work_mode, exp_min, exp_max, salary_min_lpa, salary_max_lpa, description`

Drop your CSV at `data/raw/job_postings.csv` (or pass `--raw path.csv`) and run the pipeline. Add new skills or aliases in `src/skill_demand/skills.py` and new title rules in `src/skill_demand/preprocess.py`.

---

## Deploy the live demo (Streamlit Community Cloud, free)

1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and click **Create app**.
3. Pick the repo, branch `main`, main file `app/streamlit_app.py`.
4. Under **Advanced settings**, choose Python 3.12 and set the app URL to `job-market-skill-demand-analyzer`.
5. Click **Deploy**. The first launch builds the processed data and model in about 30 seconds; after that it loads instantly.

The badge and link at the top of this README point to that URL.

---

## About the data

Job boards such as Naukri, LinkedIn and Indeed do not allow their postings to be redistributed, so this repository ships a **calibrated synthetic dataset** (`data/raw/job_postings.csv`, 12,000 rows) produced by a documented, seeded generator (`src/skill_demand/generate_data.py`). It is built to behave like real Indian tech hiring data:

* **Roles and skills:** 10 role families, each with its own skill-mention probabilities.
* **Time trends:** skill popularity drifts month by month (GenAI rising, Hadoop falling) and the role mix shifts toward GenAI roles. Hiring follows Indian seasonality, with a Jan to Mar peak and a December dip.
* **Salaries in LPA:** driven by role, city, experience, company type (IT services, startup, product, MNC, GCC) and skills. About 28% of postings hide their pay, as is common on Indian job boards.
* **Messy text:** skill aliases, inconsistent capitalisation and 48 title variants, so the NLP layer has real work to do.

Because the true effects are known, the project can **validate its own methods**: the hedonic regression recovers the simulated skill premiums with a correlation of 0.96, and the extractor's precision and recall are measured against ground truth (see `tests/`). The *methods* are the deliverable; the specific numbers describe the simulation, not the live market.

**How did my assumptions compare with the real data?** I built the simulation before I had the real postings. It was close on the basics (SQL 60% simulated against 62% real, Python 57% against 61%) and right about the direction for Databricks, Snowflake and Hadoop. It was far too excited about GenAI and guessed that TensorFlow was falling, which the real postings do not show.

---

## Project structure

```
job-market-skill-demand-analyzer/
├── app/streamlit_app.py           # interactive dashboard (real page in real_market.py)
├── data/
│   ├── raw/job_postings.csv       # 12,000 postings (synthetic, reproducible)
│   ├── real/                      # counts from 94,291 real postings
│   ├── sample/                    # 200-row sample for a quick look
│   └── processed/                 # analysis tables + metrics.json (model and clean data are rebuilt)
├── notebooks/01_skill_demand_analysis.ipynb   # full EDA and modelling walkthrough
├── reports/
│   ├── figures/                   # static charts used above
│   └── screenshots/               # dashboard screenshots + demo.gif
├── src/skill_demand/
│   ├── real_data.py               # real postings: cleaning, role-adjusted trends, advice
│   ├── skills.py                  # taxonomy + skill extraction
│   ├── preprocess.py              # title normalisation, cleaning, skill matrix
│   ├── analysis.py                # demand, trends, co-occurrence, hedonic premiums
│   ├── model.py                   # salary model with out-of-time validation
│   ├── recommender.py             # role fit + skill-gap recommendations
│   ├── viz.py                     # matplotlib figures
│   ├── generate_data.py           # documented synthetic data generator
│   └── pipeline.py                # end-to-end runner
├── tests/                         # 29 pytest tests (extraction, data, analysis, model, app)
├── Makefile · pyproject.toml · requirements.txt
└── .github/workflows/ci.yml       # runs the pipeline and tests on every push
```

## Tech stack

Python · pandas · NumPy · scikit-learn · regex-based NLP · matplotlib · Plotly · Streamlit · pytest · GitHub Actions

## Possible extensions

* Refresh the real counts when the source publishes later months.
* Replace regex extraction with an LLM or a fine-tuned NER model for unseen skills, keeping the regex as a fast baseline.
* Add city-level and company-level demand forecasting (Prophet or SARIMA on monthly shares).

## License

MIT. See [LICENSE](LICENSE).

---

*Built by [Digvijay](https://github.com/digvijay-data). Open to freelance data analysis, ML and dashboard projects.*
