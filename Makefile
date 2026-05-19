.PHONY: setup eda train evaluate dashboard test all

VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "✓ venv ready. Activate with: source $(VENV)/bin/activate"

train:
	$(PYTHON) -m src.model_training

evaluate:
	$(PYTHON) -m src.evaluation

eda:
	$(VENV)/bin/jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb \
		--output notebooks/01_eda_executed.ipynb

dashboard:
	$(VENV)/bin/streamlit run app/streamlit_app.py

test:
	$(VENV)/bin/pytest tests/ -v

all: setup train evaluate dashboard
