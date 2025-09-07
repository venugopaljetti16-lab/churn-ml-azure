"""Model drift detection and monitoring module."""

import logging
from typing import Dict, List, Tuple, Any
import json
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

from ..config import settings

logger = logging.getLogger(__name__)


class PopulationStabilityIndex:
    """Calculate Population Stability Index (PSI) for drift detection."""
    
    def __init__(self, n_bins: int = 10, min_pct: float = 0.0001):
        self.n_bins = n_bins
        self.min_pct = min_pct  # Minimum percentage to avoid log(0)
        self.reference_bins = None
        self.reference_dist = None
    
    def fit(self, reference_data: np.ndarray):
        """Fit the PSI calculator on reference data."""
        # Create bins based on reference data quantiles
        self.reference_bins = np.linspace(
            reference_data.min(), 
            reference_data.max(), 
            self.n_bins + 1
        )
        
        # Calculate reference distribution
        hist, _ = np.histogram(reference_data, bins=self.reference_bins)
        self.reference_dist = hist / len(reference_data)
        
        # Apply minimum percentage
        self.reference_dist = np.maximum(self.reference_dist, self.min_pct)
        
        logger.info(f"PSI fitted on {len(reference_data)} reference samples")
    
    def calculate(self, current_data: np.ndarray) -> float:
        """Calculate PSI between current and reference data."""
        if self.reference_bins is None or self.reference_dist is None:
            raise ValueError("PSI not fitted. Call fit() first.")
        
        # Calculate current distribution
        hist, _ = np.histogram(current_data, bins=self.reference_bins)
        current_dist = hist / len(current_data)
        current_dist = np.maximum(current_dist, self.min_pct)
        
        # Calculate PSI
        psi = np.sum((current_dist - self.reference_dist) * 
                    np.log(current_dist / self.reference_dist))
        
        return psi


class DriftDetector:
    """Comprehensive drift detection for churn prediction models."""
    
    def __init__(self, psi_threshold: float = None):
        self.psi_threshold = psi_threshold or settings.PSI_THRESHOLD
        self.psi_calculators = {}
        self.reference_stats = {}
        self.drift_history = []
    
    def fit_reference(self, reference_data: pd.DataFrame, feature_columns: List[str]):
        """Fit drift detector on reference data."""
        logger.info(f"Fitting drift detector on {len(reference_data)} reference samples")
        
        self.feature_columns = feature_columns
        
        for column in feature_columns:
            if column in reference_data.columns:
                # Fit PSI calculator
                psi_calc = PopulationStabilityIndex()
                psi_calc.fit(reference_data[column].values)
                self.psi_calculators[column] = psi_calc
                
                # Store reference statistics
                self.reference_stats[column] = {
                    'mean': reference_data[column].mean(),
                    'std': reference_data[column].std(),
                    'min': reference_data[column].min(),
                    'max': reference_data[column].max(),
                    'median': reference_data[column].median(),
                    'q25': reference_data[column].quantile(0.25),
                    'q75': reference_data[column].quantile(0.75)
                }
        
        logger.info(f"Drift detector fitted for {len(self.psi_calculators)} features")
    
    def detect_drift(self, current_data: pd.DataFrame, 
                    batch_id: str = None) -> Dict[str, Any]:
        """Detect drift in current data batch."""
        if not self.psi_calculators:
            raise ValueError("Drift detector not fitted. Call fit_reference() first.")
        
        batch_id = batch_id or f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"Detecting drift for batch {batch_id} with {len(current_data)} samples")
        
        drift_results = {
            'batch_id': batch_id,
            'timestamp': datetime.now().isoformat(),
            'sample_count': len(current_data),
            'feature_drift': {},
            'overall_drift': False,
            'high_drift_features': [],
            'drift_summary': {}
        }
        
        drift_features = []
        
        for column in self.feature_columns:
            if column not in current_data.columns:
                logger.warning(f"Feature {column} not found in current data")
                continue
            
            feature_results = self._analyze_feature_drift(
                column, current_data[column].values
            )
            
            drift_results['feature_drift'][column] = feature_results
            
            # Check if feature has significant drift
            if feature_results['psi'] > self.psi_threshold:
                drift_features.append(column)
        
        # Overall drift assessment
        drift_results['high_drift_features'] = drift_features
        drift_results['overall_drift'] = len(drift_features) > 0
        
        # Drift summary
        all_psi_values = [
            result['psi'] for result in drift_results['feature_drift'].values()
        ]
        drift_results['drift_summary'] = {
            'mean_psi': np.mean(all_psi_values),
            'max_psi': np.max(all_psi_values),
            'features_with_drift': len(drift_features),
            'drift_percentage': len(drift_features) / len(self.feature_columns) * 100
        }
        
        # Store in history
        self.drift_history.append(drift_results)
        
        # Log results
        self._log_drift_results(drift_results)
        
        return drift_results
    
    def _analyze_feature_drift(self, feature_name: str, 
                              current_values: np.ndarray) -> Dict[str, Any]:
        """Analyze drift for a single feature."""
        results = {
            'feature_name': feature_name,
            'psi': 0.0,
            'statistical_tests': {},
            'distribution_stats': {},
            'drift_detected': False
        }
        
        # Calculate PSI
        if feature_name in self.psi_calculators:
            psi = self.psi_calculators[feature_name].calculate(current_values)
            results['psi'] = psi
            results['drift_detected'] = psi > self.psi_threshold
        
        # Statistical tests
        if feature_name in self.reference_stats:
            ref_stats = self.reference_stats[feature_name]
            
            # Current statistics
            current_stats = {
                'mean': np.mean(current_values),
                'std': np.std(current_values),
                'min': np.min(current_values),
                'max': np.max(current_values),
                'median': np.median(current_values),
                'q25': np.percentile(current_values, 25),
                'q75': np.percentile(current_values, 75)
            }
            
            results['distribution_stats'] = {
                'reference': ref_stats,
                'current': current_stats,
                'mean_shift': (current_stats['mean'] - ref_stats['mean']) / ref_stats['std'],
                'std_ratio': current_stats['std'] / ref_stats['std']
            }
            
            # Statistical significance tests (if applicable)
            try:
                # Kolmogorov-Smirnov test for distribution comparison
                # Note: This is a simplified approach - in practice, you'd compare with reference data
                results['statistical_tests']['mean_shift'] = abs(
                    results['distribution_stats']['mean_shift']
                ) > 2.0  # 2 standard deviations
                
                results['statistical_tests']['variance_change'] = (
                    results['distribution_stats']['std_ratio'] < 0.5 or 
                    results['distribution_stats']['std_ratio'] > 2.0
                )
            except Exception as e:
                logger.warning(f"Statistical test failed for {feature_name}: {e}")
        
        return results
    
    def _log_drift_results(self, results: Dict[str, Any]):
        """Log drift detection results."""
        drift_summary = results['drift_summary']
        
        if results['overall_drift']:
            logger.warning(
                f"DRIFT DETECTED in batch {results['batch_id']}: "
                f"{drift_summary['features_with_drift']} features "
                f"({drift_summary['drift_percentage']:.1f}%) "
                f"Max PSI: {drift_summary['max_psi']:.4f}"
            )
            
            for feature in results['high_drift_features']:
                psi = results['feature_drift'][feature]['psi']
                logger.warning(f"  High drift in {feature}: PSI = {psi:.4f}")
        else:
            logger.info(
                f"No significant drift detected in batch {results['batch_id']} "
                f"(Mean PSI: {drift_summary['mean_psi']:.4f})"
            )
    
    def get_drift_report(self, n_recent_batches: int = 10) -> Dict[str, Any]:
        """Generate drift monitoring report."""
        if not self.drift_history:
            return {"message": "No drift history available"}
        
        recent_history = self.drift_history[-n_recent_batches:]
        
        # Aggregate statistics
        drift_counts = sum(1 for batch in recent_history if batch['overall_drift'])
        total_batches = len(recent_history)
        
        # Feature-level drift frequency
        feature_drift_freq = {}
        for feature in self.feature_columns:
            drift_count = sum(
                1 for batch in recent_history 
                if feature in batch.get('high_drift_features', [])
            )
            feature_drift_freq[feature] = {
                'drift_frequency': drift_count / total_batches,
                'drift_count': drift_count
            }
        
        # PSI trends
        psi_trends = {}
        for feature in self.feature_columns:
            psi_values = []
            for batch in recent_history:
                if feature in batch['feature_drift']:
                    psi_values.append(batch['feature_drift'][feature]['psi'])
            
            if psi_values:
                psi_trends[feature] = {
                    'mean_psi': np.mean(psi_values),
                    'max_psi': np.max(psi_values),
                    'trend': 'increasing' if len(psi_values) > 1 and psi_values[-1] > psi_values[0] else 'stable'
                }
        
        report = {
            'report_timestamp': datetime.now().isoformat(),
            'analysis_period': {
                'batches_analyzed': total_batches,
                'drift_batches': drift_counts,
                'drift_rate': drift_counts / total_batches
            },
            'feature_drift_frequency': feature_drift_freq,
            'psi_trends': psi_trends,
            'recommendations': self._generate_recommendations(feature_drift_freq, psi_trends)
        }
        
        return report
    
    def _generate_recommendations(self, feature_drift_freq: Dict, 
                                psi_trends: Dict) -> List[str]:
        """Generate recommendations based on drift analysis."""
        recommendations = []
        
        # High drift frequency features
        high_drift_features = [
            feature for feature, stats in feature_drift_freq.items()
            if stats['drift_frequency'] > 0.5
        ]
        
        if high_drift_features:
            recommendations.append(
                f"Monitor features with high drift frequency: {', '.join(high_drift_features)}"
            )
            recommendations.append("Consider retraining model or updating feature engineering")
        
        # High PSI features
        high_psi_features = [
            feature for feature, stats in psi_trends.items()
            if stats.get('max_psi', 0) > self.psi_threshold * 2
        ]
        
        if high_psi_features:
            recommendations.append(
                f"Investigate data quality for features: {', '.join(high_psi_features)}"
            )
        
        # Increasing trends
        trending_features = [
            feature for feature, stats in psi_trends.items()
            if stats.get('trend') == 'increasing' and stats.get('max_psi', 0) > self.psi_threshold
        ]
        
        if trending_features:
            recommendations.append(
                f"Features showing increasing drift trend: {', '.join(trending_features)}"
            )
        
        if not recommendations:
            recommendations.append("Model stability looks good. Continue monitoring.")
        
        return recommendations
    
    def export_drift_history(self, output_path: str):
        """Export drift history to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.drift_history, f, indent=2, default=str)
        
        logger.info(f"Drift history exported to {output_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Demo drift detection
    from ..data.features import create_features_pipeline
    
    try:
        X, y = create_features_pipeline()
        
        # Split data to simulate reference and current batches
        split_idx = int(len(X) * 0.8)
        reference_data = X[:split_idx]
        current_data = X[split_idx:]
        
        # Initialize drift detector
        detector = DriftDetector()
        detector.fit_reference(reference_data, list(X.columns))
        
        # Detect drift
        drift_results = detector.detect_drift(current_data, "demo_batch")
        
        print("\nDrift Detection Results:")
        print(f"Overall drift detected: {drift_results['overall_drift']}")
        print(f"Features with drift: {len(drift_results['high_drift_features'])}")
        print(f"Mean PSI: {drift_results['drift_summary']['mean_psi']:.4f}")
        
        if drift_results['high_drift_features']:
            print("\nHigh drift features:")
            for feature in drift_results['high_drift_features']:
                psi = drift_results['feature_drift'][feature]['psi']
                print(f"  {feature}: PSI = {psi:.4f}")
        
        # Generate report
        report = detector.get_drift_report()
        print(f"\nDrift rate over analyzed period: {report['analysis_period']['drift_rate']:.2%}")
        
    except Exception as e:
        logger.error(f"Drift detection demo failed: {e}")
        print(f"Error: {e}")
        print("Note: Make sure to run feature engineering first.")