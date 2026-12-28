.DEFAULT_GOAL := help
PYTHON := .venv/bin/python
PYTHON_BIN ?= python3.13

.PHONY: help check-tools check-setup setup start dev test test-gpu lint ui-build loadtest loadtest-compare compare-servers readme-numbers same-answers prefix-check join-pause demo-load demo record-demo monitoring-up monitoring-down

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-17s %s\n", $$1, $$2}'

check-tools:
	@test "$$(uname -sm)" = "Darwin arm64" || (echo "This server is made for an Apple Silicon Mac."; exit 1)
	@command -v $(PYTHON_BIN) >/dev/null || (echo "$(PYTHON_BIN) not found. Install Python 3.13, or pass PYTHON_BIN=/path/to/python3.13"; exit 1)
	@command -v npm >/dev/null || (echo "npm not found. Install Node 24."; exit 1)

check-setup:
	@test -x $(PYTHON) || (echo "Not set up yet. Run make setup first."; exit 1)

setup: check-tools ## Create .env, install backend + frontend deps, and build the UI
	@test -f .env || cp .env.example .env
	$(PYTHON_BIN) -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r backend/requirements-dev.txt
	$(MAKE) ui-build
	@echo "Done. Run make start, then open http://127.0.0.1:8000"

start: check-setup ## Run backend API and built UI together on http://127.0.0.1:8000
	@test -f frontend/dist/index.html || (cd frontend && npm run build)
	PYTHONPATH=backend $(PYTHON) -m app.main

dev: check-setup ## Run backend (:8000) and frontend hot-reload (:5173) together
	@echo "UI with hot reload: http://localhost:5173 (Ctrl+C stops it and the server)"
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

compare-servers: check-setup ## Load test my server and mlx_lm.server in turns, about 30 minutes (needs a quiet Mac)
	caffeinate -i $(PYTHON) scripts/compare_servers.py

readme-numbers: ## Draw the chart in the README and print its table, from the result files
	$(PYTHON) scripts/readme_numbers.py

same-answers: check-setup ## Compare 48 answers with batching off and on, token by token (loads the real model)
	$(PYTHON) scripts/same_answers.py

prefix-check: ## Compare cold and warm time to first token with a long shared prompt
	$(PYTHON) scripts/prefix_cache_check.py

join-pause: ## Measure how long one user's stream stops while a second user joins
	$(PYTHON) scripts/join_pause_check.py $(ARGS)

demo-load: ## Send a short burst of chat requests to the running server so the Load page has something to show
	cd frontend && npm run demo-load

demo: ## Build the recorded demo (static files, no server needed) and serve it on http://localhost:4173
	@test -d frontend/node_modules || (cd frontend && npm ci)
	cd frontend && npm run demo

record-demo: check-setup ## Record the demo: 8 users with batching on and off, and one answer (needs a quiet Mac)
	caffeinate -i $(PYTHON) scripts/record_demo.py
	cd frontend && npx vitest run src/lib/recordings.test.ts

monitoring-up: ## Start Prometheus and Grafana in Docker, for the server on this Mac
	docker compose -f monitoring/docker-compose.yml up -d --wait
	@echo "Dashboard: http://127.0.0.1:3005   Prometheus: http://127.0.0.1:9095"

monitoring-down: ## Stop Prometheus and Grafana, keep the stored metrics
	docker compose -f monitoring/docker-compose.yml down
