"""Skill taxonomy and rule-based skill extraction from free-text job descriptions.

Each canonical skill has a category and a list of aliases (the different ways
recruiters write the same thing: "PowerBI", "Power BI", "sklearn", "scikit learn" ...).
Aliases are compiled into one case-insensitive regex per skill with custom
boundaries so that "C++", "CI/CD" and "Node.js" match correctly while
"R" does not match inside words such as "React".
"""

from __future__ import annotations

import re
from functools import lru_cache

# canonical skill -> (category, [aliases])
SKILL_TAXONOMY: dict[str, tuple[str, list[str]]] = {
    # Programming languages
    "Python": ("Programming", ["python"]),
    "SQL": ("Programming", ["sql", "t-sql", "pl/sql"]),
    "R": ("Programming", ["r", "r programming"]),
    "Java": ("Programming", ["java", "core java"]),
    "Scala": ("Programming", ["scala"]),
    "JavaScript": ("Programming", ["javascript", "js", "es6"]),
    "TypeScript": ("Programming", ["typescript"]),
    "Golang": ("Programming", ["golang", "go lang"]),
    "C++": ("Programming", ["c++", "cpp"]),
    # Analytics & BI
    "Excel": ("Analytics & BI", ["excel", "ms excel", "advanced excel"]),
    "Power BI": ("Analytics & BI", ["power bi", "powerbi", "power-bi"]),
    "Tableau": ("Analytics & BI", ["tableau"]),
    "Looker": ("Analytics & BI", ["looker", "looker studio"]),
    "Statistics": ("Analytics & BI", ["statistics", "statistical analysis", "statistical modelling", "statistical modeling"]),
    "A/B Testing": ("Analytics & BI", ["a/b testing", "ab testing", "experimentation"]),
    "Pandas": ("Analytics & BI", ["pandas"]),
    "NumPy": ("Analytics & BI", ["numpy"]),
    # ML & AI
    "Machine Learning": ("ML & AI", ["machine learning", "ml models", "ml algorithms"]),
    "Deep Learning": ("ML & AI", ["deep learning", "neural networks"]),
    "scikit-learn": ("ML & AI", ["scikit-learn", "sklearn", "scikit learn"]),
    "TensorFlow": ("ML & AI", ["tensorflow", "keras"]),
    "PyTorch": ("ML & AI", ["pytorch", "torch"]),
    "NLP": ("ML & AI", ["nlp", "natural language processing"]),
    "Computer Vision": ("ML & AI", ["computer vision", "opencv"]),
    "LLMs": ("Generative AI", ["llm", "llms", "large language models", "large language model"]),
    "Generative AI": ("Generative AI", ["generative ai", "genai", "gen ai", "gen-ai"]),
    "LangChain": ("Generative AI", ["langchain", "langgraph"]),
    "RAG": ("Generative AI", ["rag", "retrieval augmented generation", "retrieval-augmented generation"]),
    "Prompt Engineering": ("Generative AI", ["prompt engineering", "prompt design"]),
    "Vector Databases": ("Generative AI", ["vector database", "vector databases", "vector db", "pinecone", "faiss", "chromadb"]),
    "MLOps": ("ML & AI", ["mlops", "ml ops", "mlflow"]),
    # Data engineering
    "Spark": ("Data Engineering", ["spark", "pyspark", "apache spark"]),
    "Airflow": ("Data Engineering", ["airflow", "apache airflow"]),
    "Kafka": ("Data Engineering", ["kafka", "apache kafka"]),
    "dbt": ("Data Engineering", ["dbt"]),
    "Snowflake": ("Data Engineering", ["snowflake"]),
    "Databricks": ("Data Engineering", ["databricks"]),
    "Hadoop": ("Data Engineering", ["hadoop", "hive", "hdfs"]),
    "ETL": ("Data Engineering", ["etl", "elt", "etl pipelines", "data pipelines"]),
    "Data Modeling": ("Data Engineering", ["data modeling", "data modelling", "dimensional modeling"]),
    # Cloud & DevOps
    "AWS": ("Cloud & DevOps", ["aws", "amazon web services"]),
    "Azure": ("Cloud & DevOps", ["azure", "microsoft azure"]),
    "GCP": ("Cloud & DevOps", ["gcp", "google cloud", "google cloud platform"]),
    "Docker": ("Cloud & DevOps", ["docker", "containerization"]),
    "Kubernetes": ("Cloud & DevOps", ["kubernetes", "k8s"]),
    "Terraform": ("Cloud & DevOps", ["terraform"]),
    "CI/CD": ("Cloud & DevOps", ["ci/cd", "cicd", "jenkins", "github actions"]),
    "Linux": ("Cloud & DevOps", ["linux", "unix", "shell scripting"]),
    "Git": ("Cloud & DevOps", ["git", "github", "gitlab"]),
    # Web & backend
    "React": ("Web & Backend", ["react", "react.js", "reactjs"]),
    "Node.js": ("Web & Backend", ["node.js", "nodejs", "node js"]),
    "Django": ("Web & Backend", ["django"]),
    "FastAPI": ("Web & Backend", ["fastapi", "fast api"]),
    "Flask": ("Web & Backend", ["flask"]),
    "Spring Boot": ("Web & Backend", ["spring boot", "springboot", "spring"]),
    "REST APIs": ("Web & Backend", ["rest api", "rest apis", "restful", "restful services"]),
    "Microservices": ("Web & Backend", ["microservices", "micro-services"]),
    "MongoDB": ("Web & Backend", ["mongodb", "mongo"]),
    "PostgreSQL": ("Web & Backend", ["postgresql", "postgres"]),
    "MySQL": ("Web & Backend", ["mysql"]),
    "Redis": ("Web & Backend", ["redis"]),
    # Professional skills
    "Communication": ("Professional", ["communication skills", "communication", "articulate"]),
    "Stakeholder Management": ("Professional", ["stakeholder management", "stakeholder communication", "client-facing"]),
    "Agile": ("Professional", ["agile", "scrum", "jira"]),
    "Problem Solving": ("Professional", ["problem solving", "problem-solving", "analytical thinking"]),
}

SKILLS: list[str] = list(SKILL_TAXONOMY)
CATEGORIES: dict[str, str] = {s: c for s, (c, _) in SKILL_TAXONOMY.items()}

# Characters that may NOT appear directly before/after a match.
# Using look-arounds instead of \b lets aliases containing +, /, . match.
_LEFT = r"(?<![A-Za-z0-9+#])"
_RIGHT = r"(?![A-Za-z0-9+#])"


@lru_cache(maxsize=1)
def _compiled() -> dict[str, re.Pattern]:
    patterns: dict[str, re.Pattern] = {}
    for skill, (_, aliases) in SKILL_TAXONOMY.items():
        # longest alias first so the regex prefers "apache spark" over "spark"
        alts = sorted({a.lower() for a in aliases}, key=len, reverse=True)
        body = "|".join(re.escape(a).replace(r"\ ", r"[\s\-]?") for a in alts)
        if skill == "R":
            # single letter: upper-case only, and not part of "R&D" / "R-squared"
            patterns[skill] = re.compile(_LEFT + r"R(?:\s+programming)?(?![A-Za-z0-9+#&\-])")
            continue
        patterns[skill] = re.compile(_LEFT + "(?:" + body + ")" + _RIGHT, re.IGNORECASE)
    return patterns


def extract_skills(text: str | None) -> list[str]:
    """Return the sorted list of canonical skills mentioned in ``text``."""
    if not text or not isinstance(text, str):
        return []
    found = [skill for skill, pat in _compiled().items() if pat.search(text)]
    # "spring" alone is ambiguous ("spring 2025 hiring"); require Java context
    if "Spring Boot" in found and "Java" not in found and not re.search(r"spring[\s\-]?boot", text, re.I):
        found.remove("Spring Boot")
    return sorted(found)


def skills_by_category(skills: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for s in skills:
        out.setdefault(CATEGORIES.get(s, "Other"), []).append(s)
    return out
