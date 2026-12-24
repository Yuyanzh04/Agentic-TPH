PY ?= .venv/bin/python
export PYTHONPATH := .

.PHONY: help test test-fast test-curator test-trainer test-recommendation lint format format-check clean-pyc

help:
	@echo 'test                Run full contract test suite'
	@echo 'test-fast           Run fast non-PyTorch offline contract tests'
	@echo 'test-curator        Run Curator contract tests'
	@echo 'test-trainer        Run Trainer contract tests'
	@echo 'test-recommendation Run Recommender contract tests'
	@echo 'lint                Run ruff linter'
	@echo 'format              Format Python sources with ruff'

test:
	$(PY) -m pytest tests/ -q

test-fast:
	$(PY) -m pytest -q \
	  --ignore=tests/test_trainer_native.py \
	  --ignore=tests/test_trainer_agent.py \
	  --ignore=tests/test_trainer_audit_gates.py \
	  --ignore=tests/test_trainer_closed_loop_real.py \
	  -k "not test_de_novo_pmhc_prediction_edit_distance_and_curator_plugin and not test_rank_tcr_strict_domain_isolation_and_directory_pool"

test-curator:
	$(PY) -m pytest tests/test_curator_*.py tests/test_accession_archive_routes.py -q

test-trainer:
	$(PY) -m pytest tests/test_trainer_*.py -q

test-recommendation:
	$(PY) -m pytest tests/test_recommender_*.py tests/test_exp_*.py -q

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff format .

format-check:
	$(PY) -m ruff format --check .

clean-pyc:
	find . -path ./.venv -prune -o -name __pycache__ -type d -print -exec rm -rf {} +
