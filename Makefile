.PHONY: setup lint test audit train tune evaluate simulate web-build web app

ifeq ($(OS),Windows_NT)
SHELL = cmd.exe
PYTHON = $(CURDIR)/.venv/Scripts/python.exe
else
PYTHON = $(CURDIR)/.venv/bin/python
endif

setup:
	python -m venv --without-pip .venv
	python -m pip --python "$(PYTHON)" install -r requirements.txt

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m ruff format --check src tests scripts

test:
	$(PYTHON) -m pytest

audit:
	$(PYTHON) -m src.audit

train:
	$(PYTHON) -m scripts.train_models
	$(PYTHON) -m scripts.tune_models

tune:
	$(PYTHON) -m scripts.tune_models

evaluate:
	$(PYTHON) -m scripts.evaluate_final_model

simulate:
	$(PYTHON) -m src.simulate

web-build:
	npm --prefix web run build

web:
	$(PYTHON) -m uvicorn api.main:app --host 127.0.0.1 --port 8000

app:
	$(PYTHON) -m streamlit run app/main.py
