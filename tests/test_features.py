"""Tests for feature engineering pipeline."""

import pytest
import pandas as pd
import numpy as np
import tempfile
from pathlib import Path

from src.data.ingest import DataIngestion, DataSchema
from src.data.features import FeatureEngineering, create_features_pipeline


class TestDataIngestion:
    """Test data ingestion functionality."""
    
    def test_data_schema_validation(self):
        """Test data schema validation."""
        # Valid data
        valid_data = {
            'customerID': 'TEST001',
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'Yes',
            'Dependents': 'No',
            'tenure': 12,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'DSL',
            'OnlineSecurity': 'Yes',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'One year',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Credit card (automatic)',
            'MonthlyCharges': 50.0,
            'TotalCharges': '600.0',
            'Churn': 'No'
        }
        
        # Should not raise exception
        schema = DataSchema(**valid_data)
        assert schema.customerID == 'TEST001'
        assert schema.SeniorCitizen == 0
        assert schema.Churn == 'No'
    
    def test_data_schema_invalid_senior_citizen(self):
        """Test invalid SeniorCitizen value."""
        invalid_data = {
            'customerID': 'TEST001',
            'gender': 'Male',
            'SeniorCitizen': 2,  # Invalid value
            'Partner': 'Yes',
            'Dependents': 'No',
            'tenure': 12,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'DSL',
            'OnlineSecurity': 'Yes',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'One year',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Credit card (automatic)',
            'MonthlyCharges': 50.0,
            'TotalCharges': '600.0',
            'Churn': 'No'
        }
        
        with pytest.raises(ValueError, match="SeniorCitizen must be 0 or 1"):
            DataSchema(**invalid_data)
    
    def test_data_schema_invalid_churn(self):
        """Test invalid Churn value."""
        invalid_data = {
            'customerID': 'TEST001',
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'Yes',
            'Dependents': 'No',
            'tenure': 12,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'DSL',
            'OnlineSecurity': 'Yes',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'One year',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Credit card (automatic)',
            'MonthlyCharges': 50.0,
            'TotalCharges': '600.0',
            'Churn': 'Maybe'  # Invalid value
        }
        
        with pytest.raises(ValueError, match="Churn must be Yes or No"):
            DataSchema(**invalid_data)
    
    def test_load_and_validate_data(self):
        """Test loading and validating sample data."""
        # Create temporary CSV file
        sample_data = pd.DataFrame([
            {
                'customerID': 'TEST001',
                'gender': 'Male',
                'SeniorCitizen': 0,
                'Partner': 'Yes',
                'Dependents': 'No',
                'tenure': 12,
                'PhoneService': 'Yes',
                'MultipleLines': 'No',
                'InternetService': 'DSL',
                'OnlineSecurity': 'Yes',
                'OnlineBackup': 'No',
                'DeviceProtection': 'No',
                'TechSupport': 'No',
                'StreamingTV': 'No',
                'StreamingMovies': 'No',
                'Contract': 'One year',
                'PaperlessBilling': 'Yes',
                'PaymentMethod': 'Credit card (automatic)',
                'MonthlyCharges': 50.0,
                'TotalCharges': '600.0',
                'Churn': 'No'
            },
            {
                'customerID': 'TEST002',
                'gender': 'Female',
                'SeniorCitizen': 1,
                'Partner': 'No',
                'Dependents': 'Yes',
                'tenure': 6,
                'PhoneService': 'Yes',
                'MultipleLines': 'Yes',
                'InternetService': 'Fiber optic',
                'OnlineSecurity': 'No',
                'OnlineBackup': 'Yes',
                'DeviceProtection': 'Yes',
                'TechSupport': 'No',
                'StreamingTV': 'Yes',
                'StreamingMovies': 'Yes',
                'Contract': 'Month-to-month',
                'PaperlessBilling': 'Yes',
                'PaymentMethod': 'Electronic check',
                'MonthlyCharges': 85.0,
                'TotalCharges': '510.0',
                'Churn': 'Yes'
            }
        ])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            sample_data.to_csv(f.name, index=False)
            temp_path = Path(f.name)
        
        try:
            # Test data ingestion
            ingestion = DataIngestion(temp_path)
            df = ingestion.load_and_validate()
            
            assert len(df) == 2
            assert 'customerID' in df.columns
            assert 'Churn' in df.columns
            assert df['TotalCharges'].dtype == 'float64'  # Should be converted
        finally:
            temp_path.unlink()  # Clean up


class TestFeatureEngineering:
    """Test feature engineering functionality."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame([
            {
                'customerID': 'TEST001',
                'gender': 'Male',
                'SeniorCitizen': 0,
                'Partner': 'Yes',
                'Dependents': 'No',
                'tenure': 12,
                'PhoneService': 'Yes',
                'MultipleLines': 'No',
                'InternetService': 'DSL',
                'OnlineSecurity': 'Yes',
                'OnlineBackup': 'No',
                'DeviceProtection': 'No',
                'TechSupport': 'No',
                'StreamingTV': 'No',
                'StreamingMovies': 'No',
                'Contract': 'One year',
                'PaperlessBilling': 'Yes',
                'PaymentMethod': 'Credit card (automatic)',
                'MonthlyCharges': 50.0,
                'TotalCharges': 600.0,
                'Churn': 'No'
            },
            {
                'customerID': 'TEST002',
                'gender': 'Female',
                'SeniorCitizen': 1,
                'Partner': 'No',
                'Dependents': 'Yes',
                'tenure': 6,
                'PhoneService': 'Yes',
                'MultipleLines': 'Yes',
                'InternetService': 'Fiber optic',
                'OnlineSecurity': 'No',
                'OnlineBackup': 'Yes',
                'DeviceProtection': 'Yes',
                'TechSupport': 'No',
                'StreamingTV': 'Yes',
                'StreamingMovies': 'Yes',
                'Contract': 'Month-to-month',
                'PaperlessBilling': 'Yes',
                'PaymentMethod': 'Electronic check',
                'MonthlyCharges': 85.0,
                'TotalCharges': 510.0,
                'Churn': 'Yes'
            }
        ])
    
    def test_feature_engineering_initialization(self):
        """Test FeatureEngineering initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            feature_store_path = Path(temp_dir) / "test_features.db"
            feature_eng = FeatureEngineering(feature_store_path)
            
            assert feature_eng.feature_store_path == feature_store_path
            assert feature_eng.conn is None
    
    def test_get_feature_columns(self):
        """Test getting feature column list."""
        with tempfile.TemporaryDirectory() as temp_dir:
            feature_store_path = Path(temp_dir) / "test_features.db"
            feature_eng = FeatureEngineering(feature_store_path)
            
            feature_columns = feature_eng.get_feature_columns()
            
            assert isinstance(feature_columns, list)
            assert len(feature_columns) > 0
            assert 'gender_male' in feature_columns
            assert 'tenure_months' in feature_columns
            assert 'monthly_charges' in feature_columns
    
    def test_prepare_model_data(self, sample_data):
        """Test preparing model data from features."""
        # Create mock features DataFrame
        features_df = pd.DataFrame({
            'customerID': ['TEST001', 'TEST002'],
            'gender_male': [1, 0],
            'tenure_months': [12, 6],
            'monthly_charges': [50.0, 85.0],
            'is_month_to_month': [0, 1],
            'churn': [0, 1]
        })
        
        with tempfile.TemporaryDirectory() as temp_dir:
            feature_store_path = Path(temp_dir) / "test_features.db"
            feature_eng = FeatureEngineering(feature_store_path)
            
            X, y = feature_eng.prepare_model_data(features_df)
            
            assert isinstance(X, pd.DataFrame)
            assert isinstance(y, pd.Series)
            assert len(X) == 2
            assert len(y) == 2
            assert 'churn' not in X.columns  # Target should be excluded
            assert y.name == 'churn'
    
    def test_feature_engineering_handles_missing_columns(self):
        """Test that feature engineering handles missing columns gracefully."""
        # Create DataFrame with missing feature columns
        incomplete_features = pd.DataFrame({
            'customerID': ['TEST001'],
            'gender_male': [1],
            'tenure_months': [12],
            'churn': [0]
            # Missing many expected features
        })
        
        with tempfile.TemporaryDirectory() as temp_dir:
            feature_store_path = Path(temp_dir) / "test_features.db"
            feature_eng = FeatureEngineering(feature_store_path)
            
            X, y = feature_eng.prepare_model_data(incomplete_features)
            
            assert len(X) == 1
            assert len(y) == 1
            # Should handle missing columns by including available ones


class TestFeaturePipeline:
    """Test complete feature pipeline integration."""
    
    def test_feature_pipeline_with_sample_data(self):
        """Test complete feature pipeline with sample data."""
        # Create sample data file
        sample_data = pd.DataFrame([
            {
                'customerID': 'TEST001',
                'gender': 'Male',
                'SeniorCitizen': 0,
                'Partner': 'Yes',
                'Dependents': 'No',
                'tenure': 12,
                'PhoneService': 'Yes',
                'MultipleLines': 'No',
                'InternetService': 'DSL',
                'OnlineSecurity': 'Yes',
                'OnlineBackup': 'No',
                'DeviceProtection': 'No',
                'TechSupport': 'No',
                'StreamingTV': 'No',
                'StreamingMovies': 'No',
                'Contract': 'One year',
                'PaperlessBilling': 'Yes',
                'PaymentMethod': 'Credit card (automatic)',
                'MonthlyCharges': 50.0,
                'TotalCharges': '600.0',
                'Churn': 'No'
            }
        ])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            sample_data.to_csv(f.name, index=False)
            temp_path = Path(f.name)
        
        try:
            # Test complete pipeline
            X, y = create_features_pipeline(temp_path)
            
            assert isinstance(X, pd.DataFrame)
            assert isinstance(y, pd.Series)
            assert len(X) == 1
            assert len(y) == 1
            assert X.shape[1] > 0  # Should have features
            
        finally:
            temp_path.unlink()  # Clean up
    
    def test_feature_pipeline_data_types(self):
        """Test that feature pipeline produces correct data types."""
        # Create sample data file
        sample_data = pd.DataFrame([
            {
                'customerID': 'TEST001',
                'gender': 'Female',
                'SeniorCitizen': 1,
                'Partner': 'No',
                'Dependents': 'Yes',
                'tenure': 24,
                'PhoneService': 'Yes',
                'MultipleLines': 'Yes',
                'InternetService': 'Fiber optic',
                'OnlineSecurity': 'No',
                'OnlineBackup': 'Yes',
                'DeviceProtection': 'Yes',
                'TechSupport': 'Yes',
                'StreamingTV': 'Yes',
                'StreamingMovies': 'No',
                'Contract': 'Two year',
                'PaperlessBilling': 'No',
                'PaymentMethod': 'Bank transfer (automatic)',
                'MonthlyCharges': 75.5,
                'TotalCharges': '1813.2',
                'Churn': 'Yes'
            }
        ])
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            sample_data.to_csv(f.name, index=False)
            temp_path = Path(f.name)
        
        try:
            X, y = create_features_pipeline(temp_path)
            
            # Check data types
            assert all(X.dtypes.apply(lambda x: pd.api.types.is_numeric_dtype(x)))
            assert pd.api.types.is_numeric_dtype(y.dtype)
            
            # Check value ranges for binary features
            binary_features = [col for col in X.columns if X[col].nunique() <= 2]
            for feature in binary_features:
                assert X[feature].min() >= 0
                assert X[feature].max() <= 1
            
        finally:
            temp_path.unlink()  # Clean up


class TestFeatureValidation:
    """Test feature validation and quality checks."""
    
    def test_feature_names_consistency(self):
        """Test that feature names are consistent."""
        with tempfile.TemporaryDirectory() as temp_dir:
            feature_store_path = Path(temp_dir) / "test_features.db"
            feature_eng = FeatureEngineering(feature_store_path)
            
            feature_columns = feature_eng.get_feature_columns()
            
            # Check naming conventions
            for feature in feature_columns:
                assert isinstance(feature, str)
                assert len(feature) > 0
                assert ' ' not in feature  # No spaces
                assert feature.islower() or '_' in feature  # Snake case or all lowercase
    
    def test_feature_completeness(self):
        """Test that all expected feature categories are present."""
        with tempfile.TemporaryDirectory() as temp_dir:
            feature_store_path = Path(temp_dir) / "test_features.db"
            feature_eng = FeatureEngineering(feature_store_path)
            
            feature_columns = feature_eng.get_feature_columns()
            
            # Expected feature categories
            expected_categories = [
                'gender',
                'senior',
                'partner',
                'dependents',
                'tenure',
                'contract',
                'phone',
                'internet',
                'charges'
            ]
            
            # Check that we have features from each category
            for category in expected_categories:
                matching_features = [f for f in feature_columns if category in f.lower()]
                assert len(matching_features) > 0, f"No features found for category: {category}"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])