.DEFAULT_GOAL := help
PYTHON := .venv/bin/python
PYTHON_BIN ?= python3.13

.PHONY: help setup start dev test test-gpu lint ui-build loadtest loadtest-compare prefix-check demo-load record-stats

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-17s %s\n", $$1, $$2}'

setup: ## Create .env, install backend + frontend deps, and build the UI
	@test -f .env || cp .env.example .env
	$(PYTHON_BIN) -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r backend/requirements-dev.txt
	$(MAKE) ui-build

start: ## Run backend API and built UI together on http://127.0.0.1:8000
	@test -f frontend/dist/index.html || (cd frontend && npm run build)
	PYTHONPATH=backend $(PYTHON) -m app.main

dev: ## Run backend (:8000) and frontend hot-reload (:5173) together
	@echo "Backend: http://127.0.0.1:8000 | Frontend: http://localhost:5173 (Ctrl+C stops both)"
	@bash -c 'trap "kill 0" EXIT INT TERM; \
		PYTHONPATH=backend $(PYTHON) -m app.main & \
		(cd frontend && npm run dev) & \
		wait'

test: ## Run backend tests on CPU (no model weights)
	$(PYTHON) -m pytest

test-gpu: ## Run tests that need the real model on the Apple GPU
	$(PYTHON) -m pytest -m gpu -v

lint: ## Check backend and scripts with ruff
	$(PYTHON) -m ruff check backend scripts
	$(PYTHON) -m ruff format --check backend scripts

ui-build: ## Install frontend deps and build the UI
	cd frontend && npm ci && npm run build

loadtest: ## Load test the running server, extra args via ARGS="--scenario long-burst" (new file in bench/results/)
	$(PYTHON) scripts/loadtest.py $(ARGS)

loadtest-compare: ## Compare saved load test results side by side
	$(PYTHON) scripts/loadtest.py --compare bench/results/*.json

prefix-check: ## Compare cold and warm time to first token with a long shared prompt
	$(PYTHON) scripts/prefix_cache_check.py

demo-load: ## Send a short burst of chat requests to the running server so the Load page has something to show
	cd frontend && npm run demo-load

record-stats: ## Record /v1/stats for the UI's player, LABEL="batching off, 8 users"
	cd frontend && npm run record -- --label "$(LABEL)"
