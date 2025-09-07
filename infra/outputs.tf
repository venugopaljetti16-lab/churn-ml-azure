# Output values for Azure ML infrastructure

# Resource Group
output "resource_group_name" {
  description = "Name of the resource group"
  value       = azurerm_resource_group.main.name
}

output "resource_group_location" {
  description = "Location of the resource group"
  value       = azurerm_resource_group.main.location
}

# Storage
output "storage_account_name" {
  description = "Name of the storage account"
  value       = azurerm_storage_account.ml_storage.name
}

output "storage_account_id" {
  description = "ID of the storage account"
  value       = azurerm_storage_account.ml_storage.id
}

output "storage_primary_endpoint" {
  description = "Primary blob endpoint of storage account"
  value       = azurerm_storage_account.ml_storage.primary_blob_endpoint
}

output "data_container_name" {
  description = "Name of the data storage container"
  value       = azurerm_storage_container.data_container.name
}

output "model_container_name" {
  description = "Name of the model storage container"
  value       = azurerm_storage_container.model_container.name
}

# Key Vault
output "key_vault_name" {
  description = "Name of the Key Vault"
  value       = azurerm_key_vault.main.name
}

output "key_vault_uri" {
  description = "URI of the Key Vault"
  value       = azurerm_key_vault.main.vault_uri
}

output "key_vault_id" {
  description = "ID of the Key Vault"
  value       = azurerm_key_vault.main.id
}

# Application Insights
output "application_insights_name" {
  description = "Name of Application Insights"
  value       = azurerm_application_insights.main.name
}

output "application_insights_instrumentation_key" {
  description = "Instrumentation key for Application Insights"
  value       = azurerm_application_insights.main.instrumentation_key
  sensitive   = true
}

output "application_insights_connection_string" {
  description = "Connection string for Application Insights"
  value       = azurerm_application_insights.main.connection_string
  sensitive   = true
}

# Container Registry
output "container_registry_name" {
  description = "Name of the Container Registry"
  value       = azurerm_container_registry.main.name
}

output "container_registry_login_server" {
  description = "Login server for the Container Registry"
  value       = azurerm_container_registry.main.login_server
}

output "container_registry_admin_username" {
  description = "Admin username for Container Registry"
  value       = azurerm_container_registry.main.admin_username
  sensitive   = true
}

# Machine Learning Workspace
output "ml_workspace_name" {
  description = "Name of the Machine Learning workspace"
  value       = azurerm_machine_learning_workspace.main.name
}

output "ml_workspace_id" {
  description = "ID of the Machine Learning workspace"
  value       = azurerm_machine_learning_workspace.main.id
}

output "ml_workspace_discovery_url" {
  description = "Discovery URL of the Machine Learning workspace"
  value       = azurerm_machine_learning_workspace.main.discovery_url
}

# Compute Cluster
output "compute_cluster_name" {
  description = "Name of the ML compute cluster"
  value       = azurerm_machine_learning_compute_cluster.cpu_cluster.name
}

output "compute_cluster_id" {
  description = "ID of the ML compute cluster"
  value       = azurerm_machine_learning_compute_cluster.cpu_cluster.id
}

# App Service
output "app_service_plan_name" {
  description = "Name of the App Service Plan"
  value       = azurerm_service_plan.main.name
}

output "app_service_plan_id" {
  description = "ID of the App Service Plan"
  value       = azurerm_service_plan.main.id
}

output "web_app_name" {
  description = "Name of the Web App"
  value       = azurerm_linux_web_app.api.name
}

output "web_app_default_hostname" {
  description = "Default hostname of the Web App"
  value       = azurerm_linux_web_app.api.default_hostname
}

output "web_app_url" {
  description = "URL of the Web App"
  value       = "https://${azurerm_linux_web_app.api.default_hostname}"
}

output "web_app_id" {
  description = "ID of the Web App"
  value       = azurerm_linux_web_app.api.id
}

# Monitoring
output "log_analytics_workspace_name" {
  description = "Name of Log Analytics workspace"
  value       = azurerm_log_analytics_workspace.main.name
}

output "log_analytics_workspace_id" {
  description = "ID of Log Analytics workspace"
  value       = azurerm_log_analytics_workspace.main.workspace_id
}

# AKS (conditional)
output "aks_cluster_name" {
  description = "Name of the AKS cluster"
  value       = var.deploy_aks ? azurerm_kubernetes_cluster.main[0].name : null
}

output "aks_cluster_fqdn" {
  description = "FQDN of the AKS cluster"
  value       = var.deploy_aks ? azurerm_kubernetes_cluster.main[0].fqdn : null
}

output "aks_cluster_kubeconfig_raw" {
  description = "Raw kubeconfig for the AKS cluster"
  value       = var.deploy_aks ? azurerm_kubernetes_cluster.main[0].kube_config_raw : null
  sensitive   = true
}

# Connection information for applications
output "azure_ml_connection_info" {
  description = "Connection information for Azure ML"
  value = {
    subscription_id    = data.azurerm_client_config.current.subscription_id
    resource_group     = azurerm_resource_group.main.name
    workspace_name     = azurerm_machine_learning_workspace.main.name
    location          = azurerm_resource_group.main.location
  }
}

output "storage_connection_info" {
  description = "Storage connection information"
  value = {
    account_name     = azurerm_storage_account.ml_storage.name
    data_container   = azurerm_storage_container.data_container.name
    model_container  = azurerm_storage_container.model_container.name
    primary_endpoint = azurerm_storage_account.ml_storage.primary_blob_endpoint
  }
}

# Environment variables for applications
output "api_environment_variables" {
  description = "Environment variables for API deployment"
  value = {
    AZURE_SUBSCRIPTION_ID    = data.azurerm_client_config.current.subscription_id
    AZURE_RESOURCE_GROUP     = azurerm_resource_group.main.name
    AZURE_ML_WORKSPACE       = azurerm_machine_learning_workspace.main.name
    AZURE_STORAGE_ACCOUNT    = azurerm_storage_account.ml_storage.name
    AZURE_STORAGE_CONTAINER  = azurerm_storage_container.data_container.name
    AZURE_KEYVAULT_NAME      = azurerm_key_vault.main.name
    APPLICATION_INSIGHTS_KEY = azurerm_application_insights.main.instrumentation_key
  }
  sensitive = true
}

# Deployment endpoints
output "api_endpoints" {
  description = "API deployment endpoints"
  value = {
    web_app_url = "https://${azurerm_linux_web_app.api.default_hostname}"
    health_url  = "https://${azurerm_linux_web_app.api.default_hostname}/health"
    docs_url    = "https://${azurerm_linux_web_app.api.default_hostname}/docs"
    predict_url = "https://${azurerm_linux_web_app.api.default_hostname}/predict"
  }
}

# Resource IDs for referencing
output "resource_ids" {
  description = "Resource IDs for cross-referencing"
  value = {
    resource_group     = azurerm_resource_group.main.id
    storage_account    = azurerm_storage_account.ml_storage.id
    key_vault         = azurerm_key_vault.main.id
    app_insights      = azurerm_application_insights.main.id
    container_registry = azurerm_container_registry.main.id
    ml_workspace      = azurerm_machine_learning_workspace.main.id
    compute_cluster   = azurerm_machine_learning_compute_cluster.cpu_cluster.id
    web_app           = azurerm_linux_web_app.api.id
    log_analytics     = azurerm_log_analytics_workspace.main.id
  }
}

# Cost information
output "estimated_monthly_cost" {
  description = "Estimated monthly cost breakdown (USD)"
  value = {
    note = "These are approximate costs and may vary based on usage"
    ml_workspace = "~$0 (workspace itself is free)"
    compute_cluster = "~$0-200 (pay-per-use, depends on training frequency)"
    storage_account = "~$5-20 (depends on data volume)"
    app_service = var.app_service_sku == "B1" ? "~$13" : var.app_service_sku == "B2" ? "~$26" : "varies"
    container_registry = "~$5 (Basic tier)"
    application_insights = "~$0-10 (depends on telemetry volume)"
    key_vault = "~$1-5"
    log_analytics = "~$5-20 (depends on log volume)"
    total_estimated = "~$30-300 per month"
  }
}

# Next steps information
output "next_steps" {
  description = "Next steps after infrastructure deployment"
  value = {
    "1_configure_secrets" = "Add required secrets to Key Vault: ${azurerm_key_vault.main.name}"
    "2_upload_data" = "Upload training data to storage container: ${azurerm_storage_container.data_container.name}"
    "3_deploy_api" = "Deploy API to Web App: ${azurerm_linux_web_app.api.name}"
    "4_configure_ci_cd" = "Set up GitHub Actions with the output environment variables"
    "5_train_models" = "Run initial model training using the ML workspace: ${azurerm_machine_learning_workspace.main.name}"
  }
}