"""Model training module with baseline, ensemble, and deep learning models."""

import logging
from pathlib import Path
from typing import Dict, Tuple, Any
import pickle
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import xgboost as xgb
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import mlflow.xgboost

from ..config import settings
from ..data.features import create_features_pipeline
from .registry import ModelRegistry

logger = logging.getLogger(__name__)


class MLPChurnPredictor(nn.Module):
    """Multi-layer perceptron for churn prediction."""
    
    def __init__(self, input_size: int, hidden_sizes: list = [128, 64, 32], dropout_rate: float = 0.3):
        super().__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class ChurnModelTrainer:
    """Train multiple churn prediction models and track with MLflow."""
    
    def __init__(self, experiment_name: str = None):
        self.experiment_name = experiment_name or settings.MLFLOW_EXPERIMENT_NAME
        self.registry = ModelRegistry()
        self.scaler = StandardScaler()
        
        # Set up MLflow
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(self.experiment_name)
    
    def prepare_data(self, test_size: float = None, random_state: int = None) -> Tuple:
        """Prepare data for training."""
        test_size = test_size or settings.TEST_SIZE
        random_state = random_state or settings.RANDOM_STATE
        
        logger.info("Loading and preparing data")
        X, y = create_features_pipeline()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        logger.info(f"Data split: Train {X_train.shape}, Test {X_test.shape}")
        logger.info(f"Train target distribution: {y_train.value_counts().to_dict()}")
        logger.info(f"Test target distribution: {y_test.value_counts().to_dict()}")
        
        return (X_train, X_test, y_train, y_test, 
                X_train_scaled, X_test_scaled)
    
    def evaluate_model(self, model, X_test, y_test, model_name: str) -> Dict[str, Any]:
        """Evaluate model and return metrics."""
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:  # PyTorch model
            model.eval()
            with torch.no_grad():
                if isinstance(X_test, np.ndarray):
                    X_test_tensor = torch.FloatTensor(X_test)
                else:
                    X_test_tensor = X_test
                y_prob = model(X_test_tensor).numpy().flatten()
        
        y_pred = (y_prob > 0.5).astype(int)
        
        auc_score = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        metrics = {
            'accuracy': report['accuracy'],
            'precision': report['1']['precision'],
            'recall': report['1']['recall'],
            'f1_score': report['1']['f1-score'],
            'auc_roc': auc_score,
            'confusion_matrix': cm.tolist()
        }
        
        logger.info(f"{model_name} Metrics:")
        logger.info(f"  AUC-ROC: {auc_score:.4f}")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
        
        return metrics
    
    def train_baseline_model(self, X_train, X_test, y_train, y_test) -> Dict[str, Any]:
        """Train baseline logistic regression model."""
        logger.info("Training baseline logistic regression model")
        
        with mlflow.start_run(run_name="baseline_logistic_regression"):
            # Train model
            model = LogisticRegression(
                random_state=settings.RANDOM_STATE,
                max_iter=1000,
                class_weight='balanced'
            )
            model.fit(X_train, y_train)
            
            # Log parameters
            mlflow.log_params({
                'model_type': 'logistic_regression',
                'max_iter': 1000,
                'class_weight': 'balanced',
                'solver': 'lbfgs'
            })
            
            # Evaluate and log metrics
            metrics = self.evaluate_model(model, X_test, y_test, "Baseline")
            mlflow.log_metrics(metrics)
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            return {'model': model, 'metrics': metrics}
    
    def train_ensemble_model(self, X_train, X_test, y_train, y_test) -> Dict[str, Any]:
        """Train XGBoost ensemble model."""
        logger.info("Training XGBoost ensemble model")
        
        with mlflow.start_run(run_name="xgboost_ensemble"):
            # Train model
            model = xgb.XGBClassifier(
                random_state=settings.RANDOM_STATE,
                eval_metric='logloss',
                use_label_encoder=False,
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8
            )
            model.fit(X_train, y_train)
            
            # Log parameters
            mlflow.log_params({
                'model_type': 'xgboost',
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8
            })
            
            # Evaluate and log metrics
            metrics = self.evaluate_model(model, X_test, y_test, "XGBoost")
            mlflow.log_metrics(metrics)
            
            # Log model
            mlflow.xgboost.log_model(model, "model")
            
            # Log feature importance
            feature_importance = dict(zip(
                [f"feature_{i}" for i in range(len(model.feature_importances_))],
                model.feature_importances_
            ))
            mlflow.log_dict(feature_importance, "feature_importance.json")
            
            return {'model': model, 'metrics': metrics}
    
    def train_deep_model(self, X_train_scaled, X_test_scaled, y_train, y_test) -> Dict[str, Any]:
        """Train deep learning MLP model."""
        logger.info("Training deep learning MLP model")
        
        with mlflow.start_run(run_name="mlp_deep_learning"):
            # Prepare data
            X_train_tensor = torch.FloatTensor(X_train_scaled)
            X_test_tensor = torch.FloatTensor(X_test_scaled)
            y_train_tensor = torch.FloatTensor(y_train.values).reshape(-1, 1)
            
            # Create model
            input_size = X_train_scaled.shape[1]
            model = MLPChurnPredictor(input_size=input_size)
            
            # Training parameters
            criterion = nn.BCELoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
            epochs = 50
            batch_size = 64
            
            # Log parameters
            mlflow.log_params({
                'model_type': 'mlp',
                'input_size': input_size,
                'hidden_sizes': [128, 64, 32],
                'dropout_rate': 0.3,
                'learning_rate': 0.001,
                'weight_decay': 1e-5,
                'epochs': epochs,
                'batch_size': batch_size
            })
            
            # Training loop
            model.train()
            n_batches = len(X_train_tensor) // batch_size + 1
            
            for epoch in range(epochs):
                epoch_loss = 0
                for i in range(0, len(X_train_tensor), batch_size):
                    batch_X = X_train_tensor[i:i+batch_size]
                    batch_y = y_train_tensor[i:i+batch_size]
                    
                    optimizer.zero_grad()
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                
                avg_loss = epoch_loss / n_batches
                if epoch % 10 == 0:
                    logger.info(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
                
                mlflow.log_metric("train_loss", avg_loss, step=epoch)
            
            # Evaluate and log metrics
            metrics = self.evaluate_model(model, X_test_scaled, y_test, "MLP")
            mlflow.log_metrics(metrics)
            
            # Log model
            mlflow.pytorch.log_model(model, "model")
            
            return {'model': model, 'metrics': metrics}
    
    def train_all_models(self) -> Dict[str, Dict[str, Any]]:
        """Train all models and return results."""
        logger.info("Starting training for all models")
        
        # Prepare data
        (X_train, X_test, y_train, y_test, 
         X_train_scaled, X_test_scaled) = self.prepare_data()
        
        results = {}
        
        try:
            # Train baseline model
            baseline_result = self.train_baseline_model(X_train, X_test, y_train, y_test)
            results['baseline'] = baseline_result
            
            # Train ensemble model
            ensemble_result = self.train_ensemble_model(X_train, X_test, y_train, y_test)
            results['ensemble'] = ensemble_result
            
            # Train deep model
            deep_result = self.train_deep_model(X_train_scaled, X_test_scaled, y_train, y_test)
            results['deep'] = deep_result
            
            # Save scaler for inference
            scaler_path = settings.get_model_registry_path() / "scaler.pkl"
            scaler_path.parent.mkdir(parents=True, exist_ok=True)
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            
            logger.info("All models trained successfully")
            
            # Compare models
            self._compare_models(results)
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
        
        return results
    
    def _compare_models(self, results: Dict[str, Dict[str, Any]]):
        """Compare model performance and log summary."""
        logger.info("\n" + "="*50)
        logger.info("MODEL COMPARISON SUMMARY")
        logger.info("="*50)
        
        comparison_data = []
        for model_name, result in results.items():
            metrics = result['metrics']
            comparison_data.append({
                'Model': model_name.title(),
                'AUC-ROC': f"{metrics['auc_roc']:.4f}",
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1_score']:.4f}"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        logger.info(f"\n{comparison_df.to_string(index=False)}")
        
        # Find best model by AUC-ROC
        best_model = max(results.items(), key=lambda x: x[1]['metrics']['auc_roc'])
        logger.info(f"\nBest model: {best_model[0].title()} (AUC-ROC: {best_model[1]['metrics']['auc_roc']:.4f})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    trainer = ChurnModelTrainer()
    results = trainer.train_all_models()
    
    print(f"\nTraining completed. Results saved to MLflow.")
    print(f"Models trained: {list(results.keys())}")