.PHONY: install data pipeline app test notebook all

install:
	pip install -r requirements.txt

data:
	python -m skill_demand.generate_data

pipeline:
	python -m skill_demand.pipeline

app:
	streamlit run app/streamlit_app.py

test:
	pytest -q

notebook:
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_skill_demand_analysis.ipynb

all: install pipeline test
