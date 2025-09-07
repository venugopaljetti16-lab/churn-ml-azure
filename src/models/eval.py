"""Model evaluation and validation module."""

import logging
from typing import Dict, List, Tuple, Any, Optional
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import mlflow

from ..config import settings

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation and validation."""
    
    def __init__(self):
        self.evaluation_results = {}
    
    def evaluate_classifier(self, model, X_test: np.ndarray, y_test: np.ndarray,
                          model_name: str, class_names: List[str] = None) -> Dict[str, Any]:
        """Comprehensive evaluation of a classifier."""
        class_names = class_names or ['No Churn', 'Churn']
        
        logger.info(f"Evaluating {model_name}")
        
        # Get predictions and probabilities
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_proba = model.decision_function(X_test)
        else:
            # For PyTorch models or custom predictors
            if hasattr(model, 'eval'):  # PyTorch model
                model.eval()
                import torch
                with torch.no_grad():
                    X_tensor = torch.FloatTensor(X_test)
                    y_proba = model(X_tensor).numpy().flatten()
            else:
                y_proba = model.predict(X_test)
        
        y_pred = (y_proba > 0.5).astype(int)
        
        # Basic metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='binary'),
            'recall': recall_score(y_test, y_pred, average='binary'),
            'f1_score': f1_score(y_test, y_pred, average='binary'),
            'roc_auc': roc_auc_score(y_test, y_proba),
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Classification report
        class_report = classification_report(y_test, y_pred, 
                                           target_names=class_names, 
                                           output_dict=True)
        metrics['classification_report'] = class_report
        
        # ROC curve data
        fpr, tpr, roc_thresholds = roc_curve(y_test, y_proba)
        metrics['roc_curve'] = {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': roc_thresholds.tolist()
        }
        
        # Precision-Recall curve data
        precision, recall, pr_thresholds = precision_recall_curve(y_test, y_proba)
        metrics['pr_curve'] = {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'thresholds': pr_thresholds.tolist()
        }
        
        # Additional business metrics
        metrics['business_metrics'] = self._calculate_business_metrics(
            y_test, y_pred, y_proba
        )
        
        # Store results
        self.evaluation_results[model_name] = metrics
        
        logger.info(f"{model_name} evaluation complete:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
        logger.info(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def _calculate_business_metrics(self, y_true: np.ndarray, 
                                   y_pred: np.ndarray, 
                                   y_proba: np.ndarray) -> Dict[str, float]:
        """Calculate business-relevant metrics."""
        # Confusion matrix components
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Business assumptions (these would come from business stakeholders)
        # Cost of false positive (unnecessary retention effort)
        cost_fp = 50  
        # Cost of false negative (lost customer)
        cost_fn = 500  
        # Cost of true positive (successful retention)
        cost_tp = 100  
        # Revenue per retained customer
        revenue_per_customer = 1000
        
        # Business metrics
        total_cost = (fp * cost_fp) + (fn * cost_fn) + (tp * cost_tp)
        total_revenue = tp * revenue_per_customer
        net_benefit = total_revenue - total_cost
        
        # Precision at different thresholds (for targeting top X% of risky customers)
        top_10_pct_threshold = np.percentile(y_proba, 90)
        top_20_pct_threshold = np.percentile(y_proba, 80)
        
        top_10_pct_predictions = (y_proba >= top_10_pct_threshold).astype(int)
        top_20_pct_predictions = (y_proba >= top_20_pct_threshold).astype(int)
        
        precision_at_10 = precision_score(y_true, top_10_pct_predictions, zero_division=0)
        precision_at_20 = precision_score(y_true, top_20_pct_predictions, zero_division=0)
        
        # Lift calculation
        overall_churn_rate = y_true.mean()
        if np.sum(top_10_pct_predictions) > 0:
            top_10_churn_rate = y_true[y_proba >= top_10_pct_threshold].mean()
            lift_at_10 = top_10_churn_rate / overall_churn_rate
        else:
            lift_at_10 = 0
        
        return {
            'total_cost': total_cost,
            'total_revenue': total_revenue,
            'net_benefit': net_benefit,
            'cost_per_prediction': total_cost / len(y_true),
            'precision_at_10_pct': precision_at_10,
            'precision_at_20_pct': precision_at_20,
            'lift_at_10_pct': lift_at_10,
            'customers_in_top_10_pct': np.sum(top_10_pct_predictions),
            'true_positives': int(tp),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_negatives': int(tn)
        }
    
    def cross_validate_model(self, model, X: np.ndarray, y: np.ndarray,
                           model_name: str, cv_folds: int = 5) -> Dict[str, Any]:
        """Perform cross-validation evaluation."""
        logger.info(f"Cross-validating {model_name} with {cv_folds} folds")
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, 
                            random_state=settings.RANDOM_STATE)
        
        # Cross-validation scores
        cv_scores = {
            'accuracy': cross_val_score(model, X, y, cv=cv, scoring='accuracy'),
            'precision': cross_val_score(model, X, y, cv=cv, scoring='precision'),
            'recall': cross_val_score(model, X, y, cv=cv, scoring='recall'),
            'f1': cross_val_score(model, X, y, cv=cv, scoring='f1'),
            'roc_auc': cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
        }
        
        # Summary statistics
        cv_summary = {}
        for metric, scores in cv_scores.items():
            cv_summary[metric] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'scores': scores.tolist()
            }
        
        logger.info(f"{model_name} CV results:")
        for metric, stats in cv_summary.items():
            logger.info(f"  {metric}: {stats['mean']:.4f} (+/- {stats['std']*2:.4f})")
        
        return cv_summary
    
    def compare_models(self, models_metrics: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """Compare multiple models and return comparison DataFrame."""
        comparison_data = []
        
        for model_name, metrics in models_metrics.items():
            row = {
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'ROC-AUC': metrics['roc_auc'],
                'Net Benefit': metrics['business_metrics']['net_benefit'],
                'Precision@10%': metrics['business_metrics']['precision_at_10_pct'],
                'Lift@10%': metrics['business_metrics']['lift_at_10_pct']
            }
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.round(4)
        
        # Rank models
        comparison_df['ROC_AUC_Rank'] = comparison_df['ROC-AUC'].rank(ascending=False)
        comparison_df['Business_Rank'] = comparison_df['Net Benefit'].rank(ascending=False)
        
        return comparison_df.sort_values('ROC-AUC', ascending=False)
    
    def generate_evaluation_report(self, output_dir: Path = None) -> Dict[str, Any]:
        """Generate comprehensive evaluation report."""
        if not self.evaluation_results:
            logger.warning("No evaluation results available")
            return {}
        
        output_dir = output_dir or Path("evaluation_reports")
        output_dir.mkdir(exist_ok=True)
        
        # Model comparison
        comparison_df = self.compare_models(self.evaluation_results)
        
        # Find best models
        best_by_auc = comparison_df.loc[comparison_df['ROC-AUC'].idxmax(), 'Model']
        best_by_business = comparison_df.loc[comparison_df['Net Benefit'].idxmax(), 'Model']
        
        # Generate report
        report = {
            'report_timestamp': pd.Timestamp.now().isoformat(),
            'models_evaluated': list(self.evaluation_results.keys()),
            'best_model_by_auc': best_by_auc,
            'best_model_by_business_value': best_by_business,
            'model_comparison': comparison_df.to_dict('records'),
            'detailed_results': self.evaluation_results,
            'recommendations': self._generate_model_recommendations(comparison_df)
        }
        
        # Save report
        report_path = output_dir / "evaluation_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Save comparison table
        comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
        
        logger.info(f"Evaluation report saved to {output_dir}")
        logger.info(f"Best model by AUC: {best_by_auc}")
        logger.info(f"Best model by business value: {best_by_business}")
        
        return report
    
    def _generate_model_recommendations(self, comparison_df: pd.DataFrame) -> List[str]:
        """Generate recommendations based on model comparison."""
        recommendations = []
        
        # Performance recommendations
        best_auc_model = comparison_df.loc[comparison_df['ROC-AUC'].idxmax()]
        best_business_model = comparison_df.loc[comparison_df['Net Benefit'].idxmax()]
        
        if best_auc_model['Model'] == best_business_model['Model']:
            recommendations.append(
                f"Deploy {best_auc_model['Model']} - best in both technical and business metrics"
            )
        else:
            recommendations.append(
                f"Consider {best_business_model['Model']} for deployment - highest business value"
            )
            recommendations.append(
                f"{best_auc_model['Model']} has highest AUC but lower business value"
            )
        
        # Specific recommendations based on metrics
        high_precision_models = comparison_df[comparison_df['Precision'] > 0.7]
        if not high_precision_models.empty:
            recommendations.append(
                f"For high-precision targeting: {', '.join(high_precision_models['Model'])}"
            )
        
        high_recall_models = comparison_df[comparison_df['Recall'] > 0.7]
        if not high_recall_models.empty:
            recommendations.append(
                f"For comprehensive churn capture: {', '.join(high_recall_models['Model'])}"
            )
        
        # Business-specific recommendations
        profitable_models = comparison_df[comparison_df['Net Benefit'] > 0]
        if len(profitable_models) < len(comparison_df):
            recommendations.append(
                "Some models show negative business value - review cost assumptions"
            )
        
        return recommendations
    
    def plot_model_comparison(self, output_dir: Path = None, 
                            figsize: Tuple[int, int] = (15, 10)):
        """Create visualization plots for model comparison."""
        if not self.evaluation_results:
            logger.warning("No evaluation results to plot")
            return
        
        output_dir = output_dir or Path("evaluation_reports")
        output_dir.mkdir(exist_ok=True)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # ROC curves
        ax1 = axes[0, 0]
        for model_name, metrics in self.evaluation_results.items():
            roc_data = metrics['roc_curve']
            ax1.plot(roc_data['fpr'], roc_data['tpr'], 
                    label=f"{model_name} (AUC = {metrics['roc_auc']:.3f})")
        
        ax1.plot([0, 1], [0, 1], 'k--', label='Random')
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Precision-Recall curves
        ax2 = axes[0, 1]
        for model_name, metrics in self.evaluation_results.items():
            pr_data = metrics['pr_curve']
            ax2.plot(pr_data['recall'], pr_data['precision'], 
                    label=f"{model_name}")
        
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision-Recall Curves')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Metrics comparison
        ax3 = axes[1, 0]
        comparison_df = self.compare_models(self.evaluation_results)
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        x = np.arange(len(comparison_df))
        width = 0.15
        
        for i, metric in enumerate(metrics_to_plot):
            ax3.bar(x + i * width, comparison_df[metric], 
                   width, label=metric)
        
        ax3.set_xlabel('Models')
        ax3.set_ylabel('Score')
        ax3.set_title('Model Performance Comparison')
        ax3.set_xticks(x + width * 2)
        ax3.set_xticklabels(comparison_df['Model'], rotation=45)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Business metrics
        ax4 = axes[1, 1]
        ax4.scatter(comparison_df['ROC-AUC'], comparison_df['Net Benefit'], 
                   s=100, alpha=0.7)
        
        for i, model in enumerate(comparison_df['Model']):
            ax4.annotate(model, 
                        (comparison_df['ROC-AUC'].iloc[i], 
                         comparison_df['Net Benefit'].iloc[i]),
                        xytext=(5, 5), textcoords='offset points')
        
        ax4.set_xlabel('ROC-AUC')
        ax4.set_ylabel('Net Business Benefit')
        ax4.set_title('Technical vs Business Performance')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_dir / "model_comparison_plots.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Model comparison plots saved to {output_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Demo evaluation (would normally be called from training script)
    print("Model Evaluator Demo")
    print("Note: This would normally be integrated with the training pipeline")
    
    # Create dummy results for demonstration
    evaluator = ModelEvaluator()
    
    # Simulate evaluation results
    dummy_results = {
        'baseline': {
            'accuracy': 0.8123,
            'precision': 0.6456,
            'recall': 0.5234,
            'f1_score': 0.5789,
            'roc_auc': 0.7654,
            'business_metrics': {
                'net_benefit': 12500,
                'precision_at_10_pct': 0.8234,
                'lift_at_10_pct': 2.1
            }
        },
        'ensemble': {
            'accuracy': 0.8456,
            'precision': 0.6789,
            'recall': 0.6123,
            'f1_score': 0.6432,
            'roc_auc': 0.8123,
            'business_metrics': {
                'net_benefit': 15600,
                'precision_at_10_pct': 0.8567,
                'lift_at_10_pct': 2.3
            }
        }
    }
    
    evaluator.evaluation_results = dummy_results
    
    # Generate comparison
    comparison = evaluator.compare_models(dummy_results)
    print("\nModel Comparison:")
    print(comparison[['Model', 'ROC-AUC', 'Net Benefit']].to_string(index=False))
    
    # Generate report
    report = evaluator.generate_evaluation_report()
    print(f"\nBest model by AUC: {report['best_model_by_auc']}")
    print(f"Best model by business value: {report['best_model_by_business_value']}")