# Run the linter, formatter and tests with a single command
.PHONY: install lint format test run

install:
	pip install -r requirements.txt

lint:
	ruff check nv app scripts tests

format:
	ruff format nv app scripts tests

test:
	python -m pytest -q

run:
	python -m streamlit run app/streamlit_app.py
