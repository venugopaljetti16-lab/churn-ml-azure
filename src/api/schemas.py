"""Pydantic schemas for API request/response models."""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, validator
from datetime import datetime


class CustomerFeatures(BaseModel):
    """Input schema for customer features."""
    
    customerID: Optional[str] = Field(None, description="Customer ID")
    
    # Demographics
    gender_male: int = Field(..., ge=0, le=1, description="1 if male, 0 if female")
    is_senior_citizen: int = Field(..., ge=0, le=1, description="1 if senior citizen")
    has_partner: int = Field(..., ge=0, le=1, description="1 if has partner")
    has_dependents: int = Field(..., ge=0, le=1, description="1 if has dependents")
    
    # Tenure and contract
    tenure_months: int = Field(..., ge=0, le=120, description="Tenure in months")
    is_month_to_month: int = Field(..., ge=0, le=1, description="1 if month-to-month contract")
    is_one_year_contract: int = Field(..., ge=0, le=1, description="1 if one-year contract")
    is_two_year_contract: int = Field(..., ge=0, le=1, description="1 if two-year contract")
    
    # Services
    has_phone_service: int = Field(..., ge=0, le=1, description="1 if has phone service")
    has_multiple_lines: int = Field(..., ge=0, le=1, description="1 if has multiple phone lines")
    has_dsl: int = Field(..., ge=0, le=1, description="1 if has DSL internet")
    has_fiber: int = Field(..., ge=0, le=1, description="1 if has fiber internet")
    no_internet: int = Field(..., ge=0, le=1, description="1 if no internet service")
    
    # Online services
    has_online_security: int = Field(..., ge=0, le=1, description="1 if has online security")
    has_online_backup: int = Field(..., ge=0, le=1, description="1 if has online backup")
    has_device_protection: int = Field(..., ge=0, le=1, description="1 if has device protection")
    has_tech_support: int = Field(..., ge=0, le=1, description="1 if has tech support")
    has_streaming_tv: int = Field(..., ge=0, le=1, description="1 if has streaming TV")
    has_streaming_movies: int = Field(..., ge=0, le=1, description="1 if has streaming movies")
    
    # Billing
    is_paperless_billing: int = Field(..., ge=0, le=1, description="1 if paperless billing")
    pays_electronic_check: int = Field(..., ge=0, le=1, description="1 if pays via electronic check")
    pays_mailed_check: int = Field(..., ge=0, le=1, description="1 if pays via mailed check")
    pays_bank_transfer: int = Field(..., ge=0, le=1, description="1 if pays via bank transfer")
    pays_credit_card: int = Field(..., ge=0, le=1, description="1 if pays via credit card")
    
    # Financial
    monthly_charges: float = Field(..., ge=0, le=200, description="Monthly charges")
    total_charges: float = Field(..., ge=0, description="Total charges to date")
    
    # Derived features
    total_services: int = Field(..., ge=0, le=10, description="Total number of services")
    avg_monthly_charges: float = Field(..., ge=0, description="Average monthly charges")
    monthly_to_total_ratio: float = Field(..., ge=0, le=1, description="Monthly to total charges ratio")
    avg_charges_per_month: float = Field(..., ge=0, description="Average charges per month")
    is_high_value_customer: int = Field(..., ge=0, le=1, description="1 if high value customer")
    high_risk_payment: int = Field(..., ge=0, le=1, description="1 if high risk payment method")
    has_streaming_bundle: int = Field(..., ge=0, le=1, description="1 if has streaming bundle")
    has_security_bundle: int = Field(..., ge=0, le=1, description="1 if has security bundle")
    
    @validator('is_month_to_month', 'is_one_year_contract', 'is_two_year_contract')
    def validate_contract_exclusivity(cls, v, values):
        """Ensure only one contract type is selected."""
        contract_fields = ['is_month_to_month', 'is_one_year_contract', 'is_two_year_contract']
        contract_sum = sum(values.get(field, 0) for field in contract_fields if field in values) + v
        if contract_sum > 1:
            raise ValueError('Only one contract type can be selected')
        return v
    
    @validator('has_dsl', 'has_fiber', 'no_internet')
    def validate_internet_exclusivity(cls, v, values):
        """Ensure only one internet type is selected."""
        internet_fields = ['has_dsl', 'has_fiber', 'no_internet']
        internet_sum = sum(values.get(field, 0) for field in internet_fields if field in values) + v
        if internet_sum > 1:
            raise ValueError('Only one internet type can be selected')
        return v
    
    @validator('pays_electronic_check', 'pays_mailed_check', 'pays_bank_transfer', 'pays_credit_card')
    def validate_payment_exclusivity(cls, v, values):
        """Ensure only one payment method is selected."""
        payment_fields = ['pays_electronic_check', 'pays_mailed_check', 'pays_bank_transfer', 'pays_credit_card']
        payment_sum = sum(values.get(field, 0) for field in payment_fields if field in values) + v
        if payment_sum > 1:
            raise ValueError('Only one payment method can be selected')
        return v


class ChurnPredictionRequest(BaseModel):
    """Request schema for churn prediction."""
    
    customer: CustomerFeatures = Field(..., description="Customer features")
    model_name: Optional[str] = Field("ensemble", description="Model to use for prediction")
    include_explanation: bool = Field(True, description="Include prediction explanation")
    
    @validator('model_name')
    def validate_model_name(cls, v):
        allowed_models = ['baseline', 'ensemble', 'deep']
        if v not in allowed_models:
            raise ValueError(f'Model must be one of: {allowed_models}')
        return v


class BatchPredictionRequest(BaseModel):
    """Request schema for batch churn prediction."""
    
    customers: List[CustomerFeatures] = Field(..., description="List of customer features")
    model_name: Optional[str] = Field("ensemble", description="Model to use for prediction")
    include_explanations: bool = Field(False, description="Include explanations for each prediction")
    batch_id: Optional[str] = Field(None, description="Batch ID for tracking")
    
    @validator('customers')
    def validate_batch_size(cls, v):
        if len(v) > 1000:
            raise ValueError('Batch size cannot exceed 1000 customers')
        if len(v) == 0:
            raise ValueError('At least one customer must be provided')
        return v


class ChurnPredictionResponse(BaseModel):
    """Response schema for churn prediction."""
    
    customer_id: Optional[str] = Field(None, description="Customer ID")
    churn_probability: float = Field(..., ge=0, le=1, description="Probability of churn")
    churn_prediction: int = Field(..., ge=0, le=1, description="Binary churn prediction")
    risk_level: str = Field(..., description="Risk level (Low/Medium/High)")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    model_used: str = Field(..., description="Model used for prediction")
    prediction_timestamp: datetime = Field(default_factory=datetime.now, description="Prediction timestamp")
    risk_factors: Optional[List[str]] = Field(None, description="Identified risk factors")
    recommendations: Optional[List[str]] = Field(None, description="Retention recommendations")


class BatchPredictionResponse(BaseModel):
    """Response schema for batch churn prediction."""
    
    batch_id: str = Field(..., description="Batch ID")
    total_customers: int = Field(..., description="Total number of customers processed")
    predictions: List[ChurnPredictionResponse] = Field(..., description="Individual predictions")
    batch_summary: Dict[str, Any] = Field(..., description="Batch summary statistics")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


class ModelInfo(BaseModel):
    """Model information schema."""
    
    name: str = Field(..., description="Model name")
    version: str = Field(..., description="Model version")
    type: str = Field(..., description="Model type")
    metrics: Dict[str, float] = Field(..., description="Model performance metrics")
    last_trained: datetime = Field(..., description="Last training timestamp")
    status: str = Field(..., description="Model status")


class HealthResponse(BaseModel):
    """Health check response schema."""
    
    status: str = Field(..., description="Service status")
    timestamp: datetime = Field(default_factory=datetime.now, description="Health check timestamp")
    version: str = Field(..., description="API version")
    model_status: Dict[str, str] = Field(..., description="Status of available models")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")


class DriftAlert(BaseModel):
    """Data drift alert schema."""
    
    alert_id: str = Field(..., description="Alert ID")
    alert_timestamp: datetime = Field(..., description="Alert timestamp")
    batch_id: str = Field(..., description="Batch ID that triggered alert")
    drift_detected: bool = Field(..., description="Whether drift was detected")
    affected_features: List[str] = Field(..., description="Features with detected drift")
    max_psi_score: float = Field(..., description="Maximum PSI score")
    alert_level: str = Field(..., description="Alert level (Low/Medium/High)")
    recommended_actions: List[str] = Field(..., description="Recommended actions")


class ErrorResponse(BaseModel):
    """Error response schema."""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(default_factory=datetime.now, description="Error timestamp")


# Example customer data for API documentation
EXAMPLE_CUSTOMER = {
    "gender_male": 1,
    "is_senior_citizen": 0,
    "has_partner": 0,
    "has_dependents": 0,
    "tenure_months": 2,
    "is_month_to_month": 1,
    "is_one_year_contract": 0,
    "is_two_year_contract": 0,
    "has_phone_service": 1,
    "has_multiple_lines": 0,
    "has_dsl": 1,
    "has_fiber": 0,
    "no_internet": 0,
    "has_online_security": 0,
    "has_online_backup": 0,
    "has_device_protection": 0,
    "has_tech_support": 0,
    "has_streaming_tv": 0,
    "has_streaming_movies": 0,
    "is_paperless_billing": 1,
    "pays_electronic_check": 1,
    "pays_mailed_check": 0,
    "pays_bank_transfer": 0,
    "pays_credit_card": 0,
    "monthly_charges": 53.85,
    "total_charges": 108.15,
    "total_services": 1,
    "avg_monthly_charges": 54.075,
    "monthly_to_total_ratio": 0.497,
    "avg_charges_per_month": 54.075,
    "is_high_value_customer": 0,
    "high_risk_payment": 1,
    "has_streaming_bundle": 0,
    "has_security_bundle": 0
}