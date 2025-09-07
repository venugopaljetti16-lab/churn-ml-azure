"""Model prediction module for inference."""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Union, Any
import json

import numpy as np
import pandas as pd
import torch
import mlflow.sklearn
import mlflow.pytorch
import mlflow.xgboost

from ..config import settings
from .train import MLPChurnPredictor

logger = logging.getLogger(__name__)


class ChurnPredictor:
    """Unified predictor for all churn models."""
    
    def __init__(self, model_name: str = "ensemble", model_version: str = "latest"):
        self.model_name = model_name
        self.model_version = model_version
        self.model = None
        self.scaler = None
        self.feature_columns = None
        
        self._load_artifacts()
    
    def _load_artifacts(self):
        """Load model, scaler, and metadata."""
        try:
            # Load scaler
            scaler_path = settings.get_model_registry_path() / "scaler.pkl"
            if scaler_path.exists():
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                logger.info("Scaler loaded successfully")
            
            # Load feature columns
            self._load_feature_columns()
            
            # Load model from MLflow
            self._load_model_from_mlflow()
            
        except Exception as e:
            logger.error(f"Failed to load artifacts: {e}")
            raise
    
    def _load_feature_columns(self):
        """Load feature column names."""
        # These should match the feature engineering output
        self.feature_columns = [
            'gender_male', 'is_senior_citizen', 'has_partner', 'has_dependents',
            'tenure_months', 'is_month_to_month', 'is_one_year_contract', 'is_two_year_contract',
            'has_phone_service', 'has_multiple_lines', 'has_dsl', 'has_fiber', 'no_internet',
            'has_online_security', 'has_online_backup', 'has_device_protection', 'has_tech_support',
            'has_streaming_tv', 'has_streaming_movies', 'is_paperless_billing',
            'pays_electronic_check', 'pays_mailed_check', 'pays_bank_transfer', 'pays_credit_card',
            'monthly_charges', 'total_charges', 'total_services', 'avg_monthly_charges',
            'monthly_to_total_ratio', 'avg_charges_per_month', 'is_high_value_customer',
            'high_risk_payment', 'has_streaming_bundle', 'has_security_bundle'
        ]
    
    def _load_model_from_mlflow(self):
        """Load model from MLflow model registry or tracking server."""
        try:
            mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
            
            # Try to load from model registry first
            try:
                if self.model_name == "baseline":
                    self.model = mlflow.sklearn.load_model(
                        f"models:/{settings.DEFAULT_MODEL_NAME}_baseline/{self.model_version}"
                    )
                elif self.model_name == "ensemble":
                    self.model = mlflow.xgboost.load_model(
                        f"models:/{settings.DEFAULT_MODEL_NAME}_ensemble/{self.model_version}"
                    )
                elif self.model_name == "deep":
                    self.model = mlflow.pytorch.load_model(
                        f"models:/{settings.DEFAULT_MODEL_NAME}_deep/{self.model_version}"
                    )
                logger.info(f"Model {self.model_name} loaded from registry")
            
            except Exception:
                # Fallback to loading from runs
                logger.warning("Could not load from registry, trying from experiment runs")
                self._load_model_from_runs()
                
        except Exception as e:
            logger.error(f"Failed to load model from MLflow: {e}")
            # Try to load local fallback model
            self._load_local_model()
    
    def _load_model_from_runs(self):
        """Load model from MLflow runs as fallback."""
        experiment = mlflow.get_experiment_by_name(settings.MLFLOW_EXPERIMENT_NAME)
        if experiment is None:
            raise ValueError(f"Experiment {settings.MLFLOW_EXPERIMENT_NAME} not found")
        
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"tags.mlflow.runName LIKE '%{self.model_name}%'",
            order_by=["start_time DESC"],
            max_results=1
        )
        
        if runs.empty:
            raise ValueError(f"No runs found for model {self.model_name}")
        
        run_id = runs.iloc[0].run_id
        
        if self.model_name == "baseline":
            self.model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
        elif self.model_name == "ensemble":
            self.model = mlflow.xgboost.load_model(f"runs:/{run_id}/model")
        elif self.model_name == "deep":
            self.model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
        
        logger.info(f"Model {self.model_name} loaded from run {run_id}")
    
    def _load_local_model(self):
        """Load local model as final fallback."""
        logger.warning("Loading placeholder model for demo purposes")
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression(random_state=42)
        # Fit on dummy data to make it usable
        X_dummy = np.random.rand(100, len(self.feature_columns))
        y_dummy = np.random.randint(0, 2, 100)
        self.model.fit(X_dummy, y_dummy)
    
    def preprocess_input(self, input_data: Union[Dict, pd.DataFrame]) -> np.ndarray:
        """Preprocess input data for prediction."""
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = input_data.copy()
        
        # Ensure all required columns are present
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0  # Default value for missing features
        
        # Reorder columns to match training data
        df = df[self.feature_columns]
        
        # Scale features if scaler is available and model needs scaling
        if self.scaler and self.model_name in ["deep"]:
            return self.scaler.transform(df)
        
        return df.values
    
    def predict_proba(self, input_data: Union[Dict, pd.DataFrame]) -> np.ndarray:
        """Predict churn probability."""
        X = self.preprocess_input(input_data)
        
        if self.model_name == "deep" and isinstance(self.model, torch.nn.Module):
            self.model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X)
                probabilities = self.model(X_tensor).numpy()
            return probabilities.flatten()
        else:
            return self.model.predict_proba(X)[:, 1]
    
    def predict(self, input_data: Union[Dict, pd.DataFrame], threshold: float = 0.5) -> np.ndarray:
        """Predict churn (binary classification)."""
        probabilities = self.predict_proba(input_data)
        return (probabilities > threshold).astype(int)
    
    def predict_with_explanation(self, input_data: Dict) -> Dict[str, Any]:
        """Predict with explanation and confidence scores."""
        probability = self.predict_proba(input_data)[0]
        prediction = int(probability > 0.5)
        
        # Risk factors based on input
        risk_factors = []
        if input_data.get('is_month_to_month', 0) == 1:
            risk_factors.append("Month-to-month contract")
        if input_data.get('pays_electronic_check', 0) == 1:
            risk_factors.append("Electronic check payment")
        if input_data.get('tenure_months', 0) < 12:
            risk_factors.append("Low tenure (< 12 months)")
        if input_data.get('no_internet', 0) == 0 and input_data.get('has_online_security', 0) == 0:
            risk_factors.append("No online security with internet service")
        
        # Retention recommendations
        recommendations = []
        if prediction == 1:  # High churn risk
            if input_data.get('is_month_to_month', 0) == 1:
                recommendations.append("Offer annual contract discount")
            if input_data.get('total_services', 0) < 3:
                recommendations.append("Cross-sell additional services")
            if input_data.get('has_tech_support', 0) == 0:
                recommendations.append("Offer tech support package")
            recommendations.append("Assign to retention specialist")
        
        return {
            'customer_id': input_data.get('customerID', 'unknown'),
            'churn_probability': float(probability),
            'churn_prediction': prediction,
            'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.3 else 'Low',
            'risk_factors': risk_factors,
            'recommendations': recommendations,
            'model_used': self.model_name,
            'confidence': float(abs(probability - 0.5) * 2)  # Distance from decision boundary
        }


def create_sample_prediction():
    """Create sample prediction for testing."""
    sample_customer = {
        'gender_male': 1,
        'is_senior_citizen': 0,
        'has_partner': 0,
        'has_dependents': 0,
        'tenure_months': 2,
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
        'customerID': 'SAMPLE-001'
    }
    
    return sample_customer


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test prediction
    try:
        predictor = ChurnPredictor(model_name="ensemble")
        sample = create_sample_prediction()
        
        result = predictor.predict_with_explanation(sample)
        
        print("\nSample Prediction Result:")
        print(json.dumps(result, indent=2))
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        print(f"Error: {e}")
        print("\nNote: Run training first to generate models, or check MLflow setup.")