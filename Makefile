.DEFAULT_GOAL := help
PYTHON := .venv/bin/python

.PHONY: help setup start dev test bench

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-8s %s\n", $$1, $$2}'

setup: ## Create .env, install backend + frontend deps, and build the UI
	@test -f .env || cp .env.example .env
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r backend/requirements.txt
	cd frontend && npm ci && npm run build

start: ## Run backend API and built UI together on http://127.0.0.1:8000
	@test -f frontend/dist/index.html || (cd frontend && npm run build)
	PYTHONPATH=backend $(PYTHON) -m app.main

dev: ## Run backend (:8000) and frontend hot-reload (:5173) together
	@echo "Backend: http://127.0.0.1:8000 | Frontend: http://localhost:5173 (Ctrl+C stops both)"
	@bash -c 'trap "kill 0" EXIT INT TERM; \
		PYTHONPATH=backend $(PYTHON) -m app.main & \
		(cd frontend && npm run dev) & \
		wait'

test: ## Run 19 backend unit & API tests (~0.25s)
	PYTHONPATH=backend $(PYTHON) -m unittest discover -s backend/tests -v

bench: ## Run 7-part GPU benchmark against http://127.0.0.1:8000
	$(PYTHON) scripts/benchmark.py
