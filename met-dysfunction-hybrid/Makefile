.PHONY: install lint format typecheck test coverage clean build docker-build docker-run demo docs

install:
	poetry install

lint:
	poetry run ruff check src tests

format:
	poetry run ruff format src tests
	poetry run black src tests

typecheck:
	poetry run mypy src

test:
	poetry run pytest

coverage:
	poetry run pytest --cov=src/met_hybrid --cov-report=html --cov-report=term

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

build:
	poetry build

docker-build:
	docker build -t met-dysfunction-hybrid .

docker-run:
	docker-compose up

demo:
	poetry run met-hybrid demo

docs:
	@echo "Documentation available in docs/ directory"

quality: lint typecheck test

all: install quality build

pre-commit:
	poetry run pre-commit install
	poetry run pre-commit run --all-files