"""Data ingestion module for loading and validating raw data."""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from pydantic import BaseModel, validator

from ..config import settings

logger = logging.getLogger(__name__)


class DataSchema(BaseModel):
    """Schema validation for the telco customer churn dataset."""
    
    customerID: str
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: str  # Can be empty string, will convert to float
    Churn: str

    @validator('SeniorCitizen')
    def validate_senior_citizen(cls, v):
        if v not in [0, 1]:
            raise ValueError('SeniorCitizen must be 0 or 1')
        return v

    @validator('Churn')
    def validate_churn(cls, v):
        if v not in ['Yes', 'No']:
            raise ValueError('Churn must be Yes or No')
        return v


class DataIngestion:
    """Handle data loading and basic validation."""
    
    def __init__(self, data_path: Optional[Path] = None):
        self.data_path = data_path or settings.get_data_path()
    
    def load_raw_data(self) -> pd.DataFrame:
        """Load raw data from CSV file."""
        try:
            logger.info(f"Loading data from {self.data_path}")
            df = pd.read_csv(self.data_path)
            logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
            return df
        except FileNotFoundError:
            logger.error(f"Data file not found: {self.data_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate data schema and handle basic data quality issues."""
        logger.info("Validating data schema")
        
        # Check required columns
        required_columns = list(DataSchema.__fields__.keys())
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Handle TotalCharges conversion
        df = df.copy()
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        # Log data quality issues
        null_counts = df.isnull().sum()
        if null_counts.any():
            logger.warning(f"Found null values: {null_counts[null_counts > 0].to_dict()}")
        
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.warning(f"Found {duplicates} duplicate rows")
            df = df.drop_duplicates()
        
        logger.info(f"Data validation complete. Final shape: {df.shape}")
        return df
    
    def load_and_validate(self) -> pd.DataFrame:
        """Load raw data and perform validation."""
        df = self.load_raw_data()
        df = self.validate_data(df)
        return df