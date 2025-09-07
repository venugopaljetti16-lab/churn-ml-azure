-- Feature engineering queries for churn prediction using DuckDB
-- This file contains SQL transformations for creating features from raw telco data

-- Create base features table
CREATE OR REPLACE TABLE base_features AS
SELECT 
    customerID,
    -- Demographics
    CASE WHEN gender = 'Male' THEN 1 ELSE 0 END as gender_male,
    SeniorCitizen as is_senior_citizen,
    CASE WHEN Partner = 'Yes' THEN 1 ELSE 0 END as has_partner,
    CASE WHEN Dependents = 'Yes' THEN 1 ELSE 0 END as has_dependents,
    
    -- Tenure and contract features
    tenure as tenure_months,
    CASE 
        WHEN tenure <= 12 THEN 'new'
        WHEN tenure <= 36 THEN 'medium'
        ELSE 'long'
    END as tenure_group,
    
    -- Contract type
    CASE 
        WHEN Contract = 'Month-to-month' THEN 1 
        ELSE 0 
    END as is_month_to_month,
    CASE 
        WHEN Contract = 'One year' THEN 1 
        ELSE 0 
    END as is_one_year_contract,
    CASE 
        WHEN Contract = 'Two year' THEN 1 
        ELSE 0 
    END as is_two_year_contract,
    
    -- Service features
    CASE WHEN PhoneService = 'Yes' THEN 1 ELSE 0 END as has_phone_service,
    CASE 
        WHEN MultipleLines = 'Yes' THEN 1 
        ELSE 0 
    END as has_multiple_lines,
    
    -- Internet service
    CASE WHEN InternetService = 'DSL' THEN 1 ELSE 0 END as has_dsl,
    CASE WHEN InternetService = 'Fiber optic' THEN 1 ELSE 0 END as has_fiber,
    CASE WHEN InternetService = 'No' THEN 1 ELSE 0 END as no_internet,
    
    -- Online services
    CASE WHEN OnlineSecurity = 'Yes' THEN 1 ELSE 0 END as has_online_security,
    CASE WHEN OnlineBackup = 'Yes' THEN 1 ELSE 0 END as has_online_backup,
    CASE WHEN DeviceProtection = 'Yes' THEN 1 ELSE 0 END as has_device_protection,
    CASE WHEN TechSupport = 'Yes' THEN 1 ELSE 0 END as has_tech_support,
    CASE WHEN StreamingTV = 'Yes' THEN 1 ELSE 0 END as has_streaming_tv,
    CASE WHEN StreamingMovies = 'Yes' THEN 1 ELSE 0 END as has_streaming_movies,
    
    -- Billing features
    CASE WHEN PaperlessBilling = 'Yes' THEN 1 ELSE 0 END as is_paperless_billing,
    
    -- Payment method
    CASE WHEN PaymentMethod = 'Electronic check' THEN 1 ELSE 0 END as pays_electronic_check,
    CASE WHEN PaymentMethod = 'Mailed check' THEN 1 ELSE 0 END as pays_mailed_check,
    CASE WHEN PaymentMethod = 'Bank transfer (automatic)' THEN 1 ELSE 0 END as pays_bank_transfer,
    CASE WHEN PaymentMethod = 'Credit card (automatic)' THEN 1 ELSE 0 END as pays_credit_card,
    
    -- Financial features
    MonthlyCharges as monthly_charges,
    COALESCE(TotalCharges, 0) as total_charges,
    
    -- Target variable
    CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END as churn
FROM raw_data;

-- Create derived features
CREATE OR REPLACE TABLE derived_features AS
SELECT 
    *,
    -- Service count features
    (has_phone_service + has_multiple_lines + has_online_security + 
     has_online_backup + has_device_protection + has_tech_support + 
     has_streaming_tv + has_streaming_movies) as total_services,
    
    -- Average monthly charges
    CASE 
        WHEN tenure_months > 0 THEN total_charges / tenure_months 
        ELSE monthly_charges 
    END as avg_monthly_charges,
    
    -- Charge ratios and differences
    CASE 
        WHEN total_charges > 0 THEN monthly_charges / total_charges 
        ELSE 0 
    END as monthly_to_total_ratio,
    
    -- Customer lifetime value proxy
    CASE 
        WHEN tenure_months > 0 THEN total_charges / tenure_months 
        ELSE 0 
    END as avg_charges_per_month,
    
    -- High value customer indicator
    CASE 
        WHEN monthly_charges > (SELECT percentile_cont(0.75) WITHIN GROUP (ORDER BY monthly_charges) FROM base_features) THEN 1 
        ELSE 0 
    END as is_high_value_customer,
    
    -- Risk factors
    CASE 
        WHEN is_month_to_month = 1 AND pays_electronic_check = 1 THEN 1 
        ELSE 0 
    END as high_risk_payment,
    
    -- Service bundling
    CASE 
        WHEN (has_streaming_tv + has_streaming_movies) >= 1 THEN 1 
        ELSE 0 
    END as has_streaming_bundle,
    
    CASE 
        WHEN (has_online_security + has_online_backup + has_device_protection + has_tech_support) >= 2 THEN 1 
        ELSE 0 
    END as has_security_bundle

FROM base_features;

-- Create final feature table with engineered features
CREATE OR REPLACE TABLE final_features AS
SELECT 
    customerID,
    -- Keep all existing features
    gender_male,
    is_senior_citizen,
    has_partner,
    has_dependents,
    tenure_months,
    is_month_to_month,
    is_one_year_contract,
    is_two_year_contract,
    has_phone_service,
    has_multiple_lines,
    has_dsl,
    has_fiber,
    no_internet,
    has_online_security,
    has_online_backup,
    has_device_protection,
    has_tech_support,
    has_streaming_tv,
    has_streaming_movies,
    is_paperless_billing,
    pays_electronic_check,
    pays_mailed_check,
    pays_bank_transfer,
    pays_credit_card,
    monthly_charges,
    total_charges,
    
    -- Add derived features
    total_services,
    avg_monthly_charges,
    monthly_to_total_ratio,
    avg_charges_per_month,
    is_high_value_customer,
    high_risk_payment,
    has_streaming_bundle,
    has_security_bundle,
    
    -- Target
    churn
    
FROM derived_features;

-- Create summary statistics for monitoring
CREATE OR REPLACE TABLE feature_stats AS
SELECT 
    'tenure_months' as feature_name,
    AVG(tenure_months) as mean_val,
    STDDEV(tenure_months) as std_val,
    MIN(tenure_months) as min_val,
    MAX(tenure_months) as max_val,
    percentile_cont(0.25) WITHIN GROUP (ORDER BY tenure_months) as q25,
    percentile_cont(0.75) WITHIN GROUP (ORDER BY tenure_months) as q75
FROM final_features

UNION ALL

SELECT 
    'monthly_charges' as feature_name,
    AVG(monthly_charges) as mean_val,
    STDDEV(monthly_charges) as std_val,
    MIN(monthly_charges) as min_val,
    MAX(monthly_charges) as max_val,
    percentile_cont(0.25) WITHIN GROUP (ORDER BY monthly_charges) as q25,
    percentile_cont(0.75) WITHIN GROUP (ORDER BY monthly_charges) as q75
FROM final_features

UNION ALL

SELECT 
    'total_charges' as feature_name,
    AVG(total_charges) as mean_val,
    STDDEV(total_charges) as std_val,
    MIN(total_charges) as min_val,
    MAX(total_charges) as max_val,
    percentile_cont(0.25) WITHIN GROUP (ORDER BY total_charges) as q25,
    percentile_cont(0.75) WITHIN GROUP (ORDER BY total_charges) as q75
FROM final_features;