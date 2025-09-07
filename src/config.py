"""Configuration management for the churn prediction project."""

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Project paths
    PROJECT_ROOT: Path = Field(default_factory=lambda: Path(__file__).parent.parent)
    DATA_PATH: str = "data/raw/telco_churn.csv"
    FEATURE_STORE_URI: str = "data/processed/features.db"
    MODEL_REGISTRY_PATH: str = "models/"
    
    # Azure ML Configuration
    AZURE_TENANT_ID: Optional[str] = None
    AZURE_CLIENT_ID: Optional[str] = None
    AZURE_CLIENT_SECRET: Optional[str] = None
    AZURE_SUBSCRIPTION_ID: Optional[str] = None
    AZURE_RESOURCE_GROUP: Optional[str] = None
    AZURE_ML_WORKSPACE: Optional[str] = None
    AZURE_STORAGE_ACCOUNT: Optional[str] = None
    AZURE_STORAGE_CONTAINER: str = "churn-data"
    
    # MLflow Configuration
    MLFLOW_TRACKING_URI: str = "http://localhost:5000"
    MLFLOW_EXPERIMENT_NAME: str = "churn-prediction"
    MLFLOW_REGISTRY_URI: str = "sqlite:///mlflow.db"
    
    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_DEBUG: bool = False
    API_TITLE: str = "Churn Prediction API"
    API_VERSION: str = "1.0.0"
    
    # Model Configuration
    DEFAULT_MODEL_NAME: str = "churn_predictor"
    MODEL_VERSION: str = "latest"
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    VALIDATION_SIZE: float = 0.1
    
    # Training Configuration
    BASELINE_MODEL: str = "logistic_regression"
    ENSEMBLE_MODEL: str = "xgboost"
    DEEP_MODEL: str = "mlp"
    
    # Monitoring Configuration
    DRIFT_THRESHOLD: float = 0.1
    PSI_THRESHOLD: float = 0.1
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True
    
    def get_data_path(self) -> Path:
        """Get the full path to the data file."""
        return self.PROJECT_ROOT / self.DATA_PATH
    
    def get_feature_store_path(self) -> Path:
        """Get the full path to the feature store."""
        return self.PROJECT_ROOT / self.FEATURE_STORE_URI
    
    def get_model_registry_path(self) -> Path:
        """Get the full path to the model registry."""
        return self.PROJECT_ROOT / self.MODEL_REGISTRY_PATH


# Global settings instance
settings = Settings()