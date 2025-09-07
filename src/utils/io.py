"""Input/Output utilities for data handling and file operations."""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging

import pandas as pd
import numpy as np

from ..config import settings
from .logging import get_logger

logger = get_logger(__name__)


class DataIO:
    """Handle data input/output operations."""
    
    @staticmethod
    def load_csv(file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load CSV file with error handling and logging."""
        file_path = Path(file_path)
        
        logger.info(f"Loading CSV from {file_path}")
        
        try:
            df = pd.read_csv(file_path, **kwargs)
            logger.info(f"Successfully loaded {len(df)} rows, {len(df.columns)} columns")
            return df
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise
    
    @staticmethod
    def save_csv(df: pd.DataFrame, file_path: Union[str, Path], 
                 create_dirs: bool = True, **kwargs) -> None:
        """Save DataFrame to CSV with error handling."""
        file_path = Path(file_path)
        
        if create_dirs:
            file_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving {len(df)} rows to {file_path}")
        
        try:
            df.to_csv(file_path, index=False, **kwargs)
            logger.info(f"Successfully saved CSV to {file_path}")
        except Exception as e:
            logger.error(f"Error saving CSV: {e}")
            raise
    
    @staticmethod
    def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
        """Load JSON file with error handling."""
        file_path = Path(file_path)
        
        logger.info(f"Loading JSON from {file_path}")
        
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            logger.info(f"Successfully loaded JSON with {len(data)} keys")
            return data
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON format: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading JSON: {e}")
            raise
    
    @staticmethod
    def save_json(data: Any, file_path: Union[str, Path], 
                  create_dirs: bool = True, **kwargs) -> None:
        """Save data to JSON file with error handling."""
        file_path = Path(file_path)
        
        if create_dirs:
            file_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving JSON to {file_path}")
        
        try:
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2, default=str, **kwargs)
            logger.info(f"Successfully saved JSON to {file_path}")
        except Exception as e:
            logger.error(f"Error saving JSON: {e}")
            raise
    
    @staticmethod
    def load_pickle(file_path: Union[str, Path]) -> Any:
        """Load pickle file with error handling."""
        file_path = Path(file_path)
        
        logger.info(f"Loading pickle from {file_path}")
        
        try:
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
            logger.info(f"Successfully loaded pickle file")
            return data
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading pickle: {e}")
            raise
    
    @staticmethod
    def save_pickle(obj: Any, file_path: Union[str, Path], 
                    create_dirs: bool = True) -> None:
        """Save object to pickle file with error handling."""
        file_path = Path(file_path)
        
        if create_dirs:
            file_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving pickle to {file_path}")
        
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(obj, f)
            logger.info(f"Successfully saved pickle to {file_path}")
        except Exception as e:
            logger.error(f"Error saving pickle: {e}")
            raise
    
    @staticmethod
    def load_parquet(file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load Parquet file with error handling."""
        file_path = Path(file_path)
        
        logger.info(f"Loading Parquet from {file_path}")
        
        try:
            df = pd.read_parquet(file_path, **kwargs)
            logger.info(f"Successfully loaded {len(df)} rows, {len(df.columns)} columns")
            return df
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading Parquet: {e}")
            raise
    
    @staticmethod
    def save_parquet(df: pd.DataFrame, file_path: Union[str, Path], 
                     create_dirs: bool = True, **kwargs) -> None:
        """Save DataFrame to Parquet file."""
        file_path = Path(file_path)
        
        if create_dirs:
            file_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving {len(df)} rows to Parquet: {file_path}")
        
        try:
            df.to_parquet(file_path, index=False, **kwargs)
            logger.info(f"Successfully saved Parquet to {file_path}")
        except Exception as e:
            logger.error(f"Error saving Parquet: {e}")
            raise


class ModelIO:
    """Handle model persistence operations."""
    
    @staticmethod
    def save_model_metadata(model_info: Dict[str, Any], 
                           model_path: Union[str, Path]) -> None:
        """Save model metadata alongside the model."""
        model_path = Path(model_path)
        metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
        
        DataIO.save_json(model_info, metadata_path)
    
    @staticmethod
    def load_model_metadata(model_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
        """Load model metadata if it exists."""
        model_path = Path(model_path)
        metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
        
        try:
            return DataIO.load_json(metadata_path)
        except FileNotFoundError:
            logger.warning(f"No metadata found for model: {model_path}")
            return None
    
    @staticmethod
    def save_training_artifacts(artifacts: Dict[str, Any], 
                               output_dir: Union[str, Path]) -> None:
        """Save training artifacts (metrics, plots, etc.)."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for name, artifact in artifacts.items():
            artifact_path = output_dir / f"{name}.json"
            DataIO.save_json(artifact, artifact_path)
        
        logger.info(f"Saved {len(artifacts)} training artifacts to {output_dir}")


class ConfigIO:
    """Handle configuration file operations."""
    
    @staticmethod
    def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
        """Load configuration from JSON or YAML file."""
        config_path = Path(config_path)
        
        if config_path.suffix.lower() == '.json':
            return DataIO.load_json(config_path)
        elif config_path.suffix.lower() in ['.yaml', '.yml']:
            try:
                import yaml
                with open(config_path, 'r') as f:
                    return yaml.safe_load(f)
            except ImportError:
                logger.error("PyYAML not installed, cannot load YAML config")
                raise
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")
    
    @staticmethod
    def save_config(config: Dict[str, Any], 
                    config_path: Union[str, Path]) -> None:
        """Save configuration to JSON or YAML file."""
        config_path = Path(config_path)
        
        if config_path.suffix.lower() == '.json':
            DataIO.save_json(config, config_path)
        elif config_path.suffix.lower() in ['.yaml', '.yml']:
            try:
                import yaml
                with open(config_path, 'w') as f:
                    yaml.dump(config, f, default_flow_style=False)
            except ImportError:
                logger.error("PyYAML not installed, cannot save YAML config")
                raise
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")


class FileValidator:
    """Validate file formats and contents."""
    
    @staticmethod
    def validate_csv_schema(df: pd.DataFrame, 
                           required_columns: List[str],
                           optional_columns: List[str] = None) -> Dict[str, Any]:
        """Validate DataFrame schema against requirements."""
        optional_columns = optional_columns or []
        
        validation_result = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'summary': {
                'total_columns': len(df.columns),
                'total_rows': len(df),
                'missing_required': [],
                'missing_optional': [],
                'extra_columns': []
            }
        }
        
        # Check required columns
        missing_required = set(required_columns) - set(df.columns)
        if missing_required:
            validation_result['valid'] = False
            validation_result['errors'].append(f"Missing required columns: {missing_required}")
            validation_result['summary']['missing_required'] = list(missing_required)
        
        # Check optional columns
        missing_optional = set(optional_columns) - set(df.columns)
        if missing_optional:
            validation_result['warnings'].append(f"Missing optional columns: {missing_optional}")
            validation_result['summary']['missing_optional'] = list(missing_optional)
        
        # Check for extra columns
        all_expected = set(required_columns + optional_columns)
        extra_columns = set(df.columns) - all_expected
        if extra_columns:
            validation_result['warnings'].append(f"Extra columns found: {extra_columns}")
            validation_result['summary']['extra_columns'] = list(extra_columns)
        
        return validation_result
    
    @staticmethod
    def validate_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
        """Validate data quality issues."""
        quality_report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'missing_values': {},
            'duplicates': 0,
            'data_types': {},
            'summary': {}
        }
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        quality_report['missing_values'] = {
            col: int(count) for col, count in missing_counts.items() if count > 0
        }
        
        # Check for duplicates
        quality_report['duplicates'] = df.duplicated().sum()
        
        # Data types
        quality_report['data_types'] = {
            col: str(dtype) for col, dtype in df.dtypes.items()
        }
        
        # Summary statistics
        total_missing = missing_counts.sum()
        quality_report['summary'] = {
            'missing_percentage': (total_missing / (len(df) * len(df.columns))) * 100,
            'duplicate_percentage': (quality_report['duplicates'] / len(df)) * 100,
            'completeness_score': 100 - (total_missing / (len(df) * len(df.columns))) * 100
        }
        
        return quality_report


def ensure_directory_exists(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if it doesn't."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_info(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Get file information including size, modification time, etc."""
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    stat = file_path.stat()
    
    return {
        'path': str(file_path),
        'size_bytes': stat.st_size,
        'size_mb': stat.st_size / (1024 * 1024),
        'modified_time': stat.st_mtime,
        'is_file': file_path.is_file(),
        'is_dir': file_path.is_dir(),
        'suffix': file_path.suffix,
        'stem': file_path.stem
    }


if __name__ == "__main__":
    # Demo IO operations
    logger.info("Testing IO utilities")
    
    # Create sample data
    sample_data = pd.DataFrame({
        'customer_id': ['C001', 'C002', 'C003'],
        'churn': [0, 1, 0],
        'monthly_charges': [50.0, 75.5, 60.0]
    })
    
    # Test CSV operations
    test_path = Path("test_data.csv")
    DataIO.save_csv(sample_data, test_path)
    loaded_data = DataIO.load_csv(test_path)
    print(f"Loaded data shape: {loaded_data.shape}")
    
    # Test JSON operations
    config = {'model_type': 'xgboost', 'n_estimators': 100}
    json_path = Path("test_config.json")
    DataIO.save_json(config, json_path)
    loaded_config = DataIO.load_json(json_path)
    print(f"Loaded config: {loaded_config}")
    
    # Test validation
    required_cols = ['customer_id', 'churn']
    optional_cols = ['monthly_charges', 'total_charges']
    
    validation = FileValidator.validate_csv_schema(
        sample_data, required_cols, optional_cols
    )
    print(f"Schema validation: {validation['valid']}")
    
    quality = FileValidator.validate_data_quality(sample_data)
    print(f"Data completeness: {quality['summary']['completeness_score']:.1f}%")
    
    # Cleanup
    test_path.unlink()
    json_path.unlink()
    
    logger.info("IO utilities demo complete")