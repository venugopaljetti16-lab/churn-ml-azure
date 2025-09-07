"""Feature engineering using DuckDB for SQL-based transformations."""

import logging
from pathlib import Path
from typing import Tuple

import duckdb
import pandas as pd

from ..config import settings
from .ingest import DataIngestion

logger = logging.getLogger(__name__)


class FeatureEngineering:
    """SQL-based feature engineering using DuckDB."""
    
    def __init__(self, feature_store_path: Path = None):
        self.feature_store_path = feature_store_path or settings.get_feature_store_path()
        self.feature_store_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = None
    
    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        """Get or create DuckDB connection."""
        if self.conn is None:
            self.conn = duckdb.connect(str(self.feature_store_path))
        return self.conn
    
    def _load_sql_queries(self) -> str:
        """Load SQL queries from file."""
        sql_file = Path(__file__).parent / "feature_sql.sql"
        with open(sql_file, 'r') as f:
            return f.read()
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create features using SQL transformations."""
        logger.info("Starting feature engineering with SQL transformations")
        
        conn = self._get_connection()
        
        # Load raw data into DuckDB
        logger.info("Loading raw data into feature store")
        conn.execute("DROP TABLE IF EXISTS raw_data")
        conn.execute("CREATE TABLE raw_data AS SELECT * FROM df")
        
        # Execute feature engineering SQL
        sql_queries = self._load_sql_queries()
        logger.info("Executing feature engineering queries")
        conn.executescript(sql_queries)
        
        # Get final features
        features_df = conn.execute("SELECT * FROM final_features").fetchdf()
        logger.info(f"Created {len(features_df)} feature records with {len(features_df.columns)} columns")
        
        # Get feature statistics
        stats_df = conn.execute("SELECT * FROM feature_stats").fetchdf()
        logger.info("Feature statistics computed")
        logger.debug(f"Feature stats:\n{stats_df}")
        
        return features_df
    
    def get_feature_columns(self) -> list:
        """Get list of feature columns (excluding ID and target)."""
        feature_columns = [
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
        return feature_columns
    
    def prepare_model_data(self, features_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and target for model training."""
        logger.info("Preparing model data")
        
        feature_columns = self.get_feature_columns()
        
        # Handle missing features gracefully
        available_features = [col for col in feature_columns if col in features_df.columns]
        missing_features = set(feature_columns) - set(available_features)
        
        if missing_features:
            logger.warning(f"Missing feature columns: {missing_features}")
        
        X = features_df[available_features].copy()
        y = features_df['churn'].copy()
        
        # Handle any remaining missing values
        X = X.fillna(0)
        
        logger.info(f"Prepared features shape: {X.shape}, target shape: {y.shape}")
        logger.info(f"Target distribution: {y.value_counts().to_dict()}")
        
        return X, y
    
    def load_features(self) -> pd.DataFrame:
        """Load existing features from feature store."""
        conn = self._get_connection()
        try:
            features_df = conn.execute("SELECT * FROM final_features").fetchdf()
            logger.info(f"Loaded {len(features_df)} feature records from store")
            return features_df
        except Exception as e:
            logger.warning(f"Could not load features from store: {e}")
            return pd.DataFrame()
    
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None


def create_features_pipeline(data_path: Path = None) -> Tuple[pd.DataFrame, pd.Series]:
    """Complete pipeline from raw data to model-ready features."""
    logger.info("Running complete feature engineering pipeline")
    
    # Load and validate raw data
    ingestion = DataIngestion(data_path)
    raw_df = ingestion.load_and_validate()
    
    # Create features
    feature_eng = FeatureEngineering()
    try:
        features_df = feature_eng.create_features(raw_df)
        X, y = feature_eng.prepare_model_data(features_df)
        return X, y
    finally:
        feature_eng.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    X, y = create_features_pipeline()
    print(f"Features created: {X.shape}")
    print(f"Feature columns: {list(X.columns)}")
    print(f"Target distribution:\n{y.value_counts()}")