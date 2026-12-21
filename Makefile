UV ?= uv
PYTHON ?= .venv/bin/python

.PHONY: install lock format format-check lint test test-unit pre-commit check run api docker-build docker-run clean

install:
	$(UV) sync --locked --extra dev
	$(UV) pip install --python $(PYTHON) \
		https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
	$(PYTHON) scripts/download_resources.py

lock:
	$(UV) lock

format:
	$(UV) run ruff format src tests Start.py scripts

format-check:
	$(UV) run ruff format --check src tests Start.py scripts

lint:
	$(UV) run ruff check src tests Start.py scripts

test:
	$(UV) run pytest

test-unit:
	$(UV) run pytest -m "not integration"

pre-commit:
	$(UV) run pre-commit run --all-files

check: lint format-check pre-commit test-unit

run:
	$(PYTHON) Start.py --input data/input/sample.txt --out output --formats xlsx --no-progress

api:
	$(UV) run uvicorn stylometrics.api:app --host 127.0.0.1 --port 8000

docker-build:
	docker build -t stylometrics .

docker-run:
	docker run --rm -p 8000:8000 stylometrics

clean:
	rm -rf .pytest_cache .ruff_cache data/output dist build htmlcov .coverage
