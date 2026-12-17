import pytest

from skill_demand.skills import SKILL_TAXONOMY, extract_skills


@pytest.mark.parametrize("text,expected", [
    ("Strong PowerBI and MS Excel skills", {"Power BI", "Excel"}),
    ("Experience with sklearn, PySpark and k8s", {"scikit-learn", "Spark", "Kubernetes"}),
    ("C++ and CI/CD with Jenkins", {"C++", "CI/CD"}),
    ("Node.js, React.js and MongoDB", {"Node.js", "React", "MongoDB"}),
    ("Build RAG pipelines with LangChain on top of large language models", {"RAG", "LangChain", "LLMs"}),
    ("Spring Boot microservices in Java", {"Spring Boot", "Microservices", "Java"}),
])
def test_aliases(text, expected):
    assert expected <= set(extract_skills(text))


def test_word_boundaries():
    # "R" must not fire on R&D or inside words; "rag" not inside "drag"
    assert "R" not in extract_skills("Our R&D team drags and drops React components")
    assert "RAG" not in extract_skills("drag and drop builder")
    assert "R" in extract_skills("Python, R, SQL")
    # "spring" alone (season) must not become Spring Boot
    assert "Spring Boot" not in extract_skills("Hiring for spring 2025 batch")


def test_empty_inputs():
    assert extract_skills("") == []
    assert extract_skills(None) == []


def test_taxonomy_well_formed():
    for skill, (cat, aliases) in SKILL_TAXONOMY.items():
        assert cat and aliases, skill
