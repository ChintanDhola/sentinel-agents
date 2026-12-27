.PHONY: help up up-d down logs ps build test lint format check clean

PYTHON ?= python
MOCK_LLM ?= true

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

up: ## Build and start the full stack in the foreground
	docker compose up --build

up-d: ## Build and start the full stack in detached mode
	docker compose up --build -d

down: ## Stop all containers and remove orphans
	docker compose down --remove-orphans

logs: ## Tail logs across all services
	docker compose logs -f --tail=100

ps: ## Show running service status
	docker compose ps

build: ## Rebuild application images
	docker compose build

test: ## Run pytest suite deterministically (MOCK_LLM=true)
	MOCK_LLM=true CHROMA_MODE=ephemeral EXECUTION_MODE=inline DATABASE_URL=sqlite:///:memory: pytest

lint: ## Run ruff linter and format check
	ruff check src tests
	ruff format --check src tests

format: ## Auto-format and fix lint issues with ruff
	ruff check --fix src tests
	ruff format src tests

check: lint test ## Run lint checks and test suite

clean: ## Remove local caches and compose volumes
	docker compose down -v --remove-orphans
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info data/chroma
