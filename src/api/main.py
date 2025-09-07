"""FastAPI application for churn prediction service."""

import logging
import time
from datetime import datetime
from typing import Dict, List, Any
import uuid
import traceback

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from ..config import settings
from ..models.predict import ChurnPredictor
from ..models.drift import DriftDetector
from ..utils.logging import setup_logging
from .schemas import (
    ChurnPredictionRequest, ChurnPredictionResponse,
    BatchPredictionRequest, BatchPredictionResponse,
    HealthResponse, ErrorResponse, ModelInfo,
    DriftAlert, EXAMPLE_CUSTOMER
)

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)

# Application metadata
app_start_time = time.time()

# FastAPI app
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description="""
    AI-Powered Customer Churn Prediction API
    
    This API provides real-time churn prediction for telecom customers using
    machine learning models including baseline logistic regression, XGBoost ensemble,
    and deep learning MLP models.
    
    Features:
    - Single customer predictions with explanations
    - Batch predictions for multiple customers
    - Model drift detection and monitoring
    - Comprehensive health checks
    """,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
predictors: Dict[str, ChurnPredictor] = {}
drift_detector: DriftDetector = None


def get_predictor(model_name: str = "ensemble") -> ChurnPredictor:
    """Get or create predictor instance."""
    if model_name not in predictors:
        try:
            predictors[model_name] = ChurnPredictor(model_name=model_name)
            logger.info(f"Initialized {model_name} predictor")
        except Exception as e:
            logger.error(f"Failed to initialize {model_name} predictor: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Failed to load model {model_name}: {str(e)}"
            )
    return predictors[model_name]


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global drift_detector
    
    logger.info("Starting Churn Prediction API")
    
    # Initialize default predictor
    try:
        get_predictor("ensemble")
        logger.info("Default predictor initialized")
    except Exception as e:
        logger.error(f"Failed to initialize default predictor: {e}")
    
    # Initialize drift detector
    try:
        drift_detector = DriftDetector()
        logger.info("Drift detector initialized")
    except Exception as e:
        logger.warning(f"Drift detector initialization failed: {e}")
    
    logger.info("API startup complete")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down Churn Prediction API")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    logger.error(f"Traceback: {traceback.format_exc()}")
    
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal Server Error",
            message="An unexpected error occurred",
            detail=str(exc) if settings.API_DEBUG else None
        ).dict()
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    uptime = time.time() - app_start_time
    
    # Check model status
    model_status = {}
    for model_name in ["baseline", "ensemble", "deep"]:
        try:
            predictor = get_predictor(model_name)
            model_status[model_name] = "healthy" if predictor.model else "error"
        except Exception:
            model_status[model_name] = "unavailable"
    
    return HealthResponse(
        status="healthy",
        version=settings.API_VERSION,
        model_status=model_status,
        uptime_seconds=uptime
    )


@app.get("/models", response_model=List[ModelInfo], tags=["Models"])
async def list_models():
    """List available models and their information."""
    models_info = []
    
    for model_name in ["baseline", "ensemble", "deep"]:
        try:
            predictor = get_predictor(model_name)
            
            # Mock model info (in production, this would come from model registry)
            model_info = ModelInfo(
                name=model_name,
                version="1.0.0",
                type=model_name,
                metrics={"roc_auc": 0.85, "precision": 0.72, "recall": 0.68},
                last_trained=datetime.now(),
                status="active" if predictor.model else "error"
            )
            models_info.append(model_info)
            
        except Exception as e:
            logger.warning(f"Could not get info for {model_name}: {e}")
            model_info = ModelInfo(
                name=model_name,
                version="unknown",
                type=model_name,
                metrics={},
                last_trained=datetime.now(),
                status="unavailable"
            )
            models_info.append(model_info)
    
    return models_info


@app.post("/predict", response_model=ChurnPredictionResponse, tags=["Prediction"])
async def predict_churn(request: ChurnPredictionRequest):
    """
    Predict customer churn probability.
    
    Returns churn probability, risk level, and actionable recommendations
    for customer retention.
    """
    try:
        predictor = get_predictor(request.model_name)
        
        # Convert request to dict
        customer_data = request.customer.dict()
        
        # Make prediction
        if request.include_explanation:
            result = predictor.predict_with_explanation(customer_data)
            
            return ChurnPredictionResponse(
                customer_id=result.get('customer_id'),
                churn_probability=result['churn_probability'],
                churn_prediction=result['churn_prediction'],
                risk_level=result['risk_level'],
                confidence=result['confidence'],
                model_used=result['model_used'],
                risk_factors=result.get('risk_factors'),
                recommendations=result.get('recommendations')
            )
        else:
            probability = predictor.predict_proba(customer_data)[0]
            prediction = int(probability > 0.5)
            
            risk_level = 'High' if probability > 0.7 else 'Medium' if probability > 0.3 else 'Low'
            
            return ChurnPredictionResponse(
                customer_id=customer_data.get('customerID'),
                churn_probability=probability,
                churn_prediction=prediction,
                risk_level=risk_level,
                confidence=abs(probability - 0.5) * 2,
                model_used=request.model_name
            )
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest, background_tasks: BackgroundTasks):
    """
    Batch prediction for multiple customers.
    
    Process multiple customers at once for efficient bulk predictions.
    Optionally includes drift detection on the batch.
    """
    start_time = time.time()
    batch_id = request.batch_id or f"batch_{uuid.uuid4().hex[:8]}"
    
    try:
        predictor = get_predictor(request.model_name)
        
        predictions = []
        probabilities = []
        
        # Process each customer
        for customer in request.customers:
            customer_data = customer.dict()
            
            if request.include_explanations:
                result = predictor.predict_with_explanation(customer_data)
                prediction = ChurnPredictionResponse(
                    customer_id=result.get('customer_id'),
                    churn_probability=result['churn_probability'],
                    churn_prediction=result['churn_prediction'],
                    risk_level=result['risk_level'],
                    confidence=result['confidence'],
                    model_used=result['model_used'],
                    risk_factors=result.get('risk_factors'),
                    recommendations=result.get('recommendations')
                )
            else:
                probability = predictor.predict_proba(customer_data)[0]
                prediction_binary = int(probability > 0.5)
                risk_level = 'High' if probability > 0.7 else 'Medium' if probability > 0.3 else 'Low'
                
                prediction = ChurnPredictionResponse(
                    customer_id=customer_data.get('customerID'),
                    churn_probability=probability,
                    churn_prediction=prediction_binary,
                    risk_level=risk_level,
                    confidence=abs(probability - 0.5) * 2,
                    model_used=request.model_name
                )
            
            predictions.append(prediction)
            probabilities.append(prediction.churn_probability)
        
        # Calculate batch summary
        batch_summary = {
            "total_customers": len(predictions),
            "predicted_churners": sum(p.churn_prediction for p in predictions),
            "churn_rate": sum(p.churn_prediction for p in predictions) / len(predictions),
            "avg_churn_probability": sum(probabilities) / len(probabilities),
            "high_risk_customers": sum(1 for p in predictions if p.risk_level == "High"),
            "medium_risk_customers": sum(1 for p in predictions if p.risk_level == "Medium"),
            "low_risk_customers": sum(1 for p in predictions if p.risk_level == "Low")
        }
        
        processing_time = (time.time() - start_time) * 1000
        
        # Schedule drift detection in background
        if drift_detector:
            background_tasks.add_task(check_batch_drift, request.customers, batch_id)
        
        return BatchPredictionResponse(
            batch_id=batch_id,
            total_customers=len(predictions),
            predictions=predictions,
            batch_summary=batch_summary,
            processing_time_ms=processing_time
        )
    
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )


async def check_batch_drift(customers: List, batch_id: str):
    """Background task for drift detection."""
    try:
        import pandas as pd
        
        # Convert customers to DataFrame
        customer_data = [customer.dict() for customer in customers]
        df = pd.DataFrame(customer_data)
        
        # Run drift detection
        if drift_detector:
            drift_results = drift_detector.detect_drift(df, batch_id)
            
            if drift_results['overall_drift']:
                logger.warning(f"Drift detected in batch {batch_id}")
                # In production, you might send alerts here
        
    except Exception as e:
        logger.error(f"Drift detection failed for batch {batch_id}: {e}")


@app.get("/drift/status", tags=["Monitoring"])
async def get_drift_status():
    """Get current drift detection status."""
    if not drift_detector:
        raise HTTPException(
            status_code=503,
            detail="Drift detector not available"
        )
    
    try:
        report = drift_detector.get_drift_report()
        return report
    except Exception as e:
        logger.error(f"Failed to get drift status: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get drift status: {str(e)}"
        )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Churn Prediction API",
        "version": settings.API_VERSION,
        "documentation": "/docs",
        "health": "/health",
        "models": "/models"
    }


# Example usage in documentation
@app.get("/example", tags=["Examples"])
async def get_example():
    """Get example customer data for testing predictions."""
    return {
        "description": "Example customer data for churn prediction",
        "example_request": {
            "customer": EXAMPLE_CUSTOMER,
            "model_name": "ensemble",
            "include_explanation": True
        },
        "usage": "POST /predict with this data structure"
    }


if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_DEBUG,
        log_level=settings.LOG_LEVEL.lower()
    )