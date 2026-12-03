PY ?= .venv/bin/python
export PYTHONPATH := .

.PHONY: help test test-fast test-curator test-trainer test-recommendation lint format format-check clean-pyc

help:
	@echo 'test                Run full contract test suite'
	@echo 'test-curator        Run Curator contract tests'
	@echo 'test-trainer        Run Trainer contract tests'
	@echo 'test-recommendation Run Recommender contract tests'
	@echo 'lint                Run ruff linter'
	@echo 'format              Format Python sources with ruff'

test:
	$(PY) -m pytest tests/ pipeline/ -q

test-fast:
	$(PY) -m pytest tests/ pipeline/ -q

test-curator:
	$(PY) -m pytest tests/ pipeline/ -q -m curator

test-trainer:
	$(PY) -m pytest tests/ pipeline/ -q -m trainer

test-recommendation:
	$(PY) -m pytest tests/ pipeline/ -q -m recommendation

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff format .

format-check:
	$(PY) -m ruff format --check .

clean-pyc:
	find . -path ./.venv -prune -o -name __pycache__ -type d -print -exec rm -rf {} +
