.PHONY: help install install-dev format lint test clean run-api run-mlflow docker-build docker-run

help: ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Available targets:'
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install production dependencies
	poetry install --only=main

install-dev: ## Install all dependencies including dev
	poetry install

format: ## Format code with black and isort
	poetry run black src/ tests/
	poetry run isort src/ tests/

lint: ## Lint code with flake8
	poetry run flake8 src/ tests/

test: ## Run tests with pytest
	poetry run pytest tests/ -v --cov=src --cov-report=html

clean: ## Clean up generated files
	rm -rf dist/
	rm -rf build/
	rm -rf *.egg-info/
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

run-api: ## Run FastAPI development server
	poetry run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

run-mlflow: ## Start MLflow tracking server
	poetry run mlflow server --host 0.0.0.0 --port 5000

train-local: ## Train models locally
	poetry run python -m src.models.train

predict: ## Run prediction on sample data
	poetry run python -m src.models.predict

docker-build: ## Build Docker image for API
	docker build -f docker/Dockerfile.api -t churn-api:latest .

docker-run: ## Run Docker container
	docker run -p 8000:8000 --env-file .env churn-api:latest

setup-data: ## Create placeholder data file
	@mkdir -p data/raw data/interim data/processed
	@touch data/raw/.gitkeep data/interim/.gitkeep data/processed/.gitkeep
	@echo "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges,Churn" > data/raw/telco_churn.csv
	@echo "# Add your Telco Customer Churn dataset here" >> data/raw/README.md
	@echo "# Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn" >> data/raw/README.md