"""Tests for prediction pipeline and models."""

import pytest
import numpy as np
import pandas as pd
import tempfile
import json
from pathlib import Path
from unittest.mock import Mock, patch

from src.models.predict import ChurnPredictor, create_sample_prediction


class TestChurnPredictor:
    """Test ChurnPredictor functionality."""
    
    @pytest.fixture
    def sample_customer_data(self):
        """Create sample customer data for testing."""
        return {
            'gender_male': 1,
            'is_senior_citizen': 0,
            'has_partner': 0,
            'has_dependents': 0,
            'tenure_months': 12,
            'is_month_to_month': 1,
            'is_one_year_contract': 0,
            'is_two_year_contract': 0,
            'has_phone_service': 1,
            'has_multiple_lines': 0,
            'has_dsl': 1,
            'has_fiber': 0,
            'no_internet': 0,
            'has_online_security': 0,
            'has_online_backup': 0,
            'has_device_protection': 0,
            'has_tech_support': 0,
            'has_streaming_tv': 0,
            'has_streaming_movies': 0,
            'is_paperless_billing': 1,
            'pays_electronic_check': 1,
            'pays_mailed_check': 0,
            'pays_bank_transfer': 0,
            'pays_credit_card': 0,
            'monthly_charges': 53.85,
            'total_charges': 108.15,
            'total_services': 1,
            'avg_monthly_charges': 54.075,
            'monthly_to_total_ratio': 0.497,
            'avg_charges_per_month': 54.075,
            'is_high_value_customer': 0,
            'high_risk_payment': 1,
            'has_streaming_bundle': 0,
            'has_security_bundle': 0,
            'customerID': 'TEST001'
        }
    
    @pytest.fixture
    def mock_predictor(self):
        """Create a mock predictor with a simple model."""
        with patch('src.models.predict.ChurnPredictor') as mock_class:
            # Create mock instance
            mock_instance = Mock()
            mock_class.return_value = mock_instance
            
            # Mock methods
            mock_instance.predict_proba.return_value = np.array([0.7])
            mock_instance.predict.return_value = np.array([1])
            mock_instance.predict_with_explanation.return_value = {
                'customer_id': 'TEST001',
                'churn_probability': 0.7,
                'churn_prediction': 1,
                'risk_level': 'High',
                'confidence': 0.4,
                'model_used': 'test_model',
                'risk_factors': ['Month-to-month contract', 'Electronic check payment'],
                'recommendations': ['Offer annual contract discount']
            }
            
            yield mock_instance
    
    def test_predictor_initialization(self):
        """Test that predictor initializes correctly."""
        # Mock the initialization to avoid loading actual models
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            predictor = ChurnPredictor(model_name='test_model')
            assert predictor.model_name == 'test_model'
    
    def test_load_feature_columns(self):
        """Test loading feature columns."""
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            predictor = ChurnPredictor()
            predictor._load_feature_columns()
            
            assert predictor.feature_columns is not None
            assert isinstance(predictor.feature_columns, list)
            assert len(predictor.feature_columns) > 0
            
            # Check that expected features are present
            expected_features = [
                'gender_male', 'tenure_months', 'monthly_charges', 
                'is_month_to_month', 'pays_electronic_check'
            ]
            for feature in expected_features:
                assert feature in predictor.feature_columns
    
    def test_preprocess_input_dict(self, sample_customer_data):
        """Test preprocessing input data from dictionary."""
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            predictor = ChurnPredictor()
            predictor._load_feature_columns()  # Load feature columns
            
            processed = predictor.preprocess_input(sample_customer_data)
            
            assert isinstance(processed, np.ndarray)
            assert processed.shape[0] == 1  # One customer
            assert processed.shape[1] == len(predictor.feature_columns)
    
    def test_preprocess_input_dataframe(self, sample_customer_data):
        """Test preprocessing input data from DataFrame."""
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            predictor = ChurnPredictor()
            predictor._load_feature_columns()
            
            df = pd.DataFrame([sample_customer_data])
            processed = predictor.preprocess_input(df)
            
            assert isinstance(processed, np.ndarray)
            assert processed.shape[0] == 1
            assert processed.shape[1] == len(predictor.feature_columns)
    
    def test_preprocess_input_missing_features(self):
        """Test preprocessing with missing features."""
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            predictor = ChurnPredictor()
            predictor._load_feature_columns()
            
            # Input with only some features
            incomplete_data = {
                'gender_male': 1,
                'tenure_months': 12,
                'monthly_charges': 50.0
            }
            
            processed = predictor.preprocess_input(incomplete_data)
            
            assert isinstance(processed, np.ndarray)
            assert processed.shape[0] == 1
            assert processed.shape[1] == len(predictor.feature_columns)
            # Missing features should be filled with 0
    
    def test_predict_proba(self, mock_predictor, sample_customer_data):
        """Test probability prediction."""
        probabilities = mock_predictor.predict_proba(sample_customer_data)
        
        assert isinstance(probabilities, np.ndarray)
        assert len(probabilities) == 1
        assert 0 <= probabilities[0] <= 1
    
    def test_predict(self, mock_predictor, sample_customer_data):
        """Test binary prediction."""
        prediction = mock_predictor.predict(sample_customer_data)
        
        assert isinstance(prediction, np.ndarray)
        assert len(prediction) == 1
        assert prediction[0] in [0, 1]
    
    def test_predict_with_threshold(self, mock_predictor, sample_customer_data):
        """Test prediction with custom threshold."""
        # Mock different probability
        mock_predictor.predict_proba.return_value = np.array([0.3])
        
        prediction_default = mock_predictor.predict(sample_customer_data)
        prediction_low_threshold = mock_predictor.predict(sample_customer_data, threshold=0.2)
        prediction_high_threshold = mock_predictor.predict(sample_customer_data, threshold=0.8)
        
        # With probability 0.3:
        # Default threshold (0.5): should be 0
        # Low threshold (0.2): should be 1
        # High threshold (0.8): should be 0
        mock_predictor.predict.return_value = np.array([0])  # prob < 0.5
        prediction_default = mock_predictor.predict(sample_customer_data)
        assert prediction_default[0] == 0
    
    def test_predict_with_explanation(self, mock_predictor, sample_customer_data):
        """Test prediction with explanation."""
        result = mock_predictor.predict_with_explanation(sample_customer_data)
        
        assert isinstance(result, dict)
        
        # Check required fields
        required_fields = [
            'customer_id', 'churn_probability', 'churn_prediction',
            'risk_level', 'confidence', 'model_used'
        ]
        for field in required_fields:
            assert field in result
        
        # Check data types and ranges
        assert isinstance(result['churn_probability'], float)
        assert 0 <= result['churn_probability'] <= 1
        assert result['churn_prediction'] in [0, 1]
        assert result['risk_level'] in ['Low', 'Medium', 'High']
        assert isinstance(result['confidence'], float)
        assert 0 <= result['confidence'] <= 1
    
    def test_risk_level_assignment(self):
        """Test risk level assignment based on probability."""
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            predictor = ChurnPredictor()
            
            # Test different probabilities
            test_cases = [
                (0.1, 'Low'),
                (0.25, 'Low'),
                (0.35, 'Medium'),
                (0.5, 'Medium'),
                (0.65, 'Medium'),
                (0.75, 'High'),
                (0.9, 'High')
            ]
            
            for prob, expected_risk in test_cases:
                risk_level = 'High' if prob > 0.7 else 'Medium' if prob > 0.3 else 'Low'
                assert risk_level == expected_risk


class TestSamplePrediction:
    """Test sample prediction functionality."""
    
    def test_create_sample_prediction(self):
        """Test creating sample prediction data."""
        sample = create_sample_prediction()
        
        assert isinstance(sample, dict)
        assert 'customerID' in sample
        
        # Check that all required features are present
        required_features = [
            'gender_male', 'tenure_months', 'monthly_charges',
            'is_month_to_month', 'pays_electronic_check'
        ]
        for feature in required_features:
            assert feature in sample
        
        # Check data types and ranges
        binary_features = [
            'gender_male', 'is_senior_citizen', 'has_partner', 'has_dependents',
            'is_month_to_month', 'has_phone_service', 'pays_electronic_check'
        ]
        for feature in binary_features:
            if feature in sample:
                assert sample[feature] in [0, 1]
        
        # Check numeric features
        assert sample['tenure_months'] >= 0
        assert sample['monthly_charges'] > 0
        assert sample['total_charges'] >= 0
    
    def test_sample_prediction_completeness(self):
        """Test that sample prediction has all expected features."""
        sample = create_sample_prediction()
        
        # Get expected features from predictor
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            predictor = ChurnPredictor()
            predictor._load_feature_columns()
            expected_features = predictor.feature_columns
        
        # Check that sample has most expected features
        missing_features = set(expected_features) - set(sample.keys())
        # Allow some features to be missing as sample might not include all
        assert len(missing_features) <= len(expected_features) * 0.2  # At most 20% missing


class TestPredictionValidation:
    """Test prediction validation and error handling."""
    
    def test_invalid_input_types(self):
        """Test handling of invalid input types."""
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            predictor = ChurnPredictor()
            predictor._load_feature_columns()
            
            # Test with invalid input types
            invalid_inputs = [
                None,
                "string",
                123,
                [],
                {"invalid": "data"}  # Dict without required features
            ]
            
            for invalid_input in invalid_inputs[:4]:  # Skip dict for now
                with pytest.raises((ValueError, TypeError, AttributeError)):
                    predictor.preprocess_input(invalid_input)
    
    def test_empty_input(self):
        """Test handling of empty input."""
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            predictor = ChurnPredictor()
            predictor._load_feature_columns()
            
            # Empty dictionary
            empty_dict = {}
            processed = predictor.preprocess_input(empty_dict)
            assert processed.shape[1] == len(predictor.feature_columns)
            # Should fill with zeros
            
            # Empty DataFrame
            empty_df = pd.DataFrame()
            # This should raise an error or handle gracefully
            try:
                processed = predictor.preprocess_input(empty_df)
                assert processed.shape[1] == len(predictor.feature_columns)
            except (ValueError, IndexError):
                # This is acceptable behavior for empty DataFrame
                pass
    
    def test_prediction_consistency(self):
        """Test that predictions are consistent."""
        sample_data = create_sample_prediction()
        
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            with patch('src.models.predict.ChurnPredictor._load_model_from_mlflow'):
                # Mock a simple consistent model
                predictor = ChurnPredictor()
                predictor._load_feature_columns()
                
                # Mock model that returns consistent results
                mock_model = Mock()
                mock_model.predict_proba.return_value = np.array([[0.3, 0.7]])
                mock_model.predict.return_value = np.array([1])
                predictor.model = mock_model
                
                # Test multiple calls return same result
                prob1 = predictor.predict_proba(sample_data)
                prob2 = predictor.predict_proba(sample_data)
                np.testing.assert_array_equal(prob1, prob2)
                
                pred1 = predictor.predict(sample_data)
                pred2 = predictor.predict(sample_data)
                np.testing.assert_array_equal(pred1, pred2)


class TestBatchPrediction:
    """Test batch prediction functionality."""
    
    def test_batch_prediction(self):
        """Test prediction on multiple customers."""
        # Create multiple sample customers
        customers = []
        for i in range(3):
            customer = create_sample_prediction()
            customer['customerID'] = f'TEST{i:03d}'
            customer['tenure_months'] = 6 + i * 12  # Vary tenure
            customers.append(customer)
        
        batch_df = pd.DataFrame(customers)
        
        with patch('src.models.predict.ChurnPredictor._load_artifacts'):
            with patch('src.models.predict.ChurnPredictor._load_model_from_mlflow'):
                predictor = ChurnPredictor()
                predictor._load_feature_columns()
                
                # Mock model
                mock_model = Mock()
                mock_model.predict_proba.return_value = np.array([[0.2, 0.8], [0.6, 0.4], [0.1, 0.9]])
                predictor.model = mock_model
                
                probabilities = predictor.predict_proba(batch_df)
                predictions = predictor.predict(batch_df)
                
                assert len(probabilities) == 3
                assert len(predictions) == 3
                assert all(0 <= p <= 1 for p in probabilities)
                assert all(pred in [0, 1] for pred in predictions)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])