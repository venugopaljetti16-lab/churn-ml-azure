"""Model registry for managing model versions and metadata."""

import logging
from typing import Dict, List, Optional, Any
from pathlib import Path
import json
from datetime import datetime

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException

from ..config import settings

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Manage model registry operations with MLflow."""
    
    def __init__(self):
        self.client = MlflowClient(tracking_uri=settings.MLFLOW_TRACKING_URI)
        self.registry_path = settings.get_model_registry_path()
        self.registry_path.mkdir(parents=True, exist_ok=True)
    
    def register_model(self, model_uri: str, model_name: str, 
                      model_type: str, metrics: Dict[str, Any],
                      tags: Dict[str, str] = None) -> str:
        """Register a model in MLflow model registry."""
        try:
            # Create registered model if it doesn't exist
            full_model_name = f"{settings.DEFAULT_MODEL_NAME}_{model_type}"
            
            try:
                self.client.create_registered_model(full_model_name)
                logger.info(f"Created new registered model: {full_model_name}")
            except MlflowException as e:
                if "already exists" in str(e):
                    logger.info(f"Registered model {full_model_name} already exists")
                else:
                    raise
            
            # Register model version
            model_version = self.client.create_model_version(
                name=full_model_name,
                source=model_uri,
                tags=tags or {}
            )
            
            version_number = model_version.version
            
            # Add metadata to version
            version_tags = {
                "model_type": model_type,
                "registered_at": datetime.now().isoformat(),
                **{f"metric_{k}": str(v) for k, v in metrics.items()}
            }
            
            for key, value in version_tags.items():
                self.client.set_model_version_tag(
                    name=full_model_name,
                    version=version_number,
                    key=key,
                    value=str(value)
                )
            
            logger.info(f"Registered model {full_model_name} version {version_number}")
            return version_number
            
        except Exception as e:
            logger.error(f"Failed to register model: {e}")
            raise
    
    def promote_model(self, model_name: str, version: str, stage: str = "Production"):
        """Promote a model version to a specific stage."""
        try:
            full_model_name = f"{settings.DEFAULT_MODEL_NAME}_{model_name}"
            
            self.client.transition_model_version_stage(
                name=full_model_name,
                version=version,
                stage=stage
            )
            
            logger.info(f"Promoted {full_model_name} v{version} to {stage}")
            
        except Exception as e:
            logger.error(f"Failed to promote model: {e}")
            raise
    
    def get_model_info(self, model_name: str, version: str = "latest") -> Dict[str, Any]:
        """Get model information and metadata."""
        try:
            full_model_name = f"{settings.DEFAULT_MODEL_NAME}_{model_name}"
            
            if version == "latest":
                # Get latest version
                model_versions = self.client.search_model_versions(
                    filter_string=f"name='{full_model_name}'"
                )
                if not model_versions:
                    raise ValueError(f"No versions found for model {full_model_name}")
                
                # Sort by version number (descending)
                model_versions.sort(key=lambda x: int(x.version), reverse=True)
                model_version = model_versions[0]
            else:
                model_version = self.client.get_model_version(
                    name=full_model_name,
                    version=version
                )
            
            # Extract metrics from tags
            metrics = {}
            for key, value in model_version.tags.items():
                if key.startswith("metric_"):
                    metric_name = key.replace("metric_", "")
                    try:
                        metrics[metric_name] = float(value)
                    except ValueError:
                        metrics[metric_name] = value
            
            return {
                "name": full_model_name,
                "version": model_version.version,
                "stage": model_version.current_stage,
                "source": model_version.source,
                "run_id": model_version.run_id,
                "creation_timestamp": model_version.creation_timestamp,
                "last_updated_timestamp": model_version.last_updated_timestamp,
                "metrics": metrics,
                "tags": model_version.tags
            }
            
        except Exception as e:
            logger.error(f"Failed to get model info: {e}")
            raise
    
    def list_models(self) -> List[Dict[str, Any]]:
        """List all registered models."""
        try:
            registered_models = self.client.search_registered_models()
            
            model_list = []
            for model in registered_models:
                if model.name.startswith(settings.DEFAULT_MODEL_NAME):
                    # Get latest version info
                    latest_versions = self.client.get_latest_versions(
                        model.name, stages=["Production", "Staging", "None"]
                    )
                    
                    for version in latest_versions:
                        model_list.append({
                            "name": model.name,
                            "version": version.version,
                            "stage": version.current_stage,
                            "creation_timestamp": version.creation_timestamp,
                            "last_updated_timestamp": version.last_updated_timestamp
                        })
            
            return model_list
            
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []
    
    def compare_models(self, model_types: List[str]) -> Dict[str, Any]:
        """Compare performance of different model types."""
        try:
            comparison = {}
            
            for model_type in model_types:
                try:
                    model_info = self.get_model_info(model_type)
                    comparison[model_type] = {
                        "version": model_info["version"],
                        "stage": model_info["stage"],
                        "metrics": model_info["metrics"],
                        "last_updated": datetime.fromtimestamp(
                            model_info["last_updated_timestamp"] / 1000
                        ).isoformat()
                    }
                except Exception as e:
                    logger.warning(f"Could not get info for {model_type}: {e}")
                    comparison[model_type] = {"error": str(e)}
            
            return comparison
            
        except Exception as e:
            logger.error(f"Failed to compare models: {e}")
            return {}
    
    def cleanup_old_versions(self, model_name: str, keep_versions: int = 5):
        """Clean up old model versions, keeping only the most recent ones."""
        try:
            full_model_name = f"{settings.DEFAULT_MODEL_NAME}_{model_name}"
            
            model_versions = self.client.search_model_versions(
                filter_string=f"name='{full_model_name}'"
            )
            
            # Sort by version number (descending)
            model_versions.sort(key=lambda x: int(x.version), reverse=True)
            
            # Skip versions in Production or Staging
            versions_to_delete = []
            kept_count = 0
            
            for version in model_versions:
                if version.current_stage in ["Production", "Staging"]:
                    continue
                
                if kept_count >= keep_versions:
                    versions_to_delete.append(version)
                else:
                    kept_count += 1
            
            # Delete old versions
            for version in versions_to_delete:
                self.client.delete_model_version(
                    name=full_model_name,
                    version=version.version
                )
                logger.info(f"Deleted {full_model_name} v{version.version}")
            
            logger.info(f"Cleanup complete. Deleted {len(versions_to_delete)} old versions")
            
        except Exception as e:
            logger.error(f"Failed to cleanup old versions: {e}")
            raise
    
    def export_model_metadata(self, output_path: Path = None) -> Dict[str, Any]:
        """Export model registry metadata to JSON."""
        try:
            output_path = output_path or (self.registry_path / "model_metadata.json")
            
            metadata = {
                "export_timestamp": datetime.now().isoformat(),
                "models": self.list_models(),
                "comparison": self.compare_models(["baseline", "ensemble", "deep"])
            }
            
            with open(output_path, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
            
            logger.info(f"Model metadata exported to {output_path}")
            return metadata
            
        except Exception as e:
            logger.error(f"Failed to export metadata: {e}")
            raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    registry = ModelRegistry()
    
    # List models
    models = registry.list_models()
    if models:
        print("\nRegistered Models:")
        for model in models:
            print(f"  {model['name']} v{model['version']} ({model['stage']})")
    else:
        print("No models found in registry")
    
    # Compare models
    comparison = registry.compare_models(["baseline", "ensemble", "deep"])
    if comparison:
        print("\nModel Comparison:")
        for model_type, info in comparison.items():
            if "error" not in info:
                metrics = info.get("metrics", {})
                auc = metrics.get("auc_roc", "N/A")
                print(f"  {model_type}: AUC-ROC = {auc}")
    
    # Export metadata
    try:
        metadata = registry.export_model_metadata()
        print(f"\nMetadata exported with {len(metadata.get('models', []))} models")
    except Exception as e:
        print(f"Export failed: {e}")