# Variables for Azure ML infrastructure

variable "resource_group_name" {
  description = "Name of the resource group"
  type        = string
  default     = "rg-churn-ml-prod"
}

variable "location" {
  description = "Azure region for resources"
  type        = string
  default     = "East US"
}

variable "environment" {
  description = "Environment name (dev, staging, prod)"
  type        = string
  default     = "prod"
}

variable "project_name" {
  description = "Project name prefix for resources"
  type        = string
  default     = "churn-ml"
}

# Storage Account
variable "storage_account_name" {
  description = "Name of the storage account for ML workspace"
  type        = string
  default     = "stchurnmlprod001"
  
  validation {
    condition     = length(var.storage_account_name) >= 3 && length(var.storage_account_name) <= 24 && can(regex("^[a-z0-9]+$", var.storage_account_name))
    error_message = "Storage account name must be 3-24 characters, lowercase letters and numbers only."
  }
}

# Key Vault
variable "keyvault_name" {
  description = "Name of the Key Vault"
  type        = string
  default     = "kv-churn-ml-prod"
}

# Application Insights
variable "app_insights_name" {
  description = "Name of Application Insights"
  type        = string
  default     = "ai-churn-ml-prod"
}

# Container Registry
variable "container_registry_name" {
  description = "Name of Container Registry"
  type        = string
  default     = "acrchurnmlprod001"
  
  validation {
    condition     = length(var.container_registry_name) >= 5 && length(var.container_registry_name) <= 50 && can(regex("^[a-zA-Z0-9]+$", var.container_registry_name))
    error_message = "Container registry name must be 5-50 characters, alphanumeric only."
  }
}

# ML Workspace
variable "ml_workspace_name" {
  description = "Name of the Machine Learning workspace"
  type        = string
  default     = "mlw-churn-ml-prod"
}

variable "public_network_access_enabled" {
  description = "Whether public network access is enabled for ML workspace"
  type        = bool
  default     = true
}

# Compute resources
variable "compute_instance_size" {
  description = "Size of compute instances for ML training"
  type        = string
  default     = "Standard_D4s_v3"
}

variable "max_compute_nodes" {
  description = "Maximum number of compute nodes in the cluster"
  type        = number
  default     = 4
  
  validation {
    condition     = var.max_compute_nodes >= 1 && var.max_compute_nodes <= 20
    error_message = "Maximum compute nodes must be between 1 and 20."
  }
}

# App Service
variable "app_service_plan_name" {
  description = "Name of the App Service Plan"
  type        = string
  default     = "asp-churn-ml-prod"
}

variable "app_service_sku" {
  description = "SKU for App Service Plan"
  type        = string
  default     = "B2"
  
  validation {
    condition = contains(["B1", "B2", "B3", "S1", "S2", "S3", "P1v2", "P2v2", "P3v2"], var.app_service_sku)
    error_message = "App Service SKU must be a valid Azure App Service SKU."
  }
}

variable "web_app_name" {
  description = "Name of the Web App for API hosting"
  type        = string
  default     = "app-churn-api-prod"
}

# Monitoring
variable "log_analytics_name" {
  description = "Name of Log Analytics workspace"
  type        = string
  default     = "log-churn-ml-prod"
}

# AKS (Optional)
variable "deploy_aks" {
  description = "Whether to deploy Azure Kubernetes Service"
  type        = bool
  default     = false
}

variable "aks_cluster_name" {
  description = "Name of the AKS cluster"
  type        = string
  default     = "aks-churn-ml-prod"
}

variable "aks_node_count" {
  description = "Number of nodes in AKS cluster"
  type        = number
  default     = 2
}

variable "aks_vm_size" {
  description = "VM size for AKS nodes"
  type        = string
  default     = "Standard_D2s_v3"
}

# Networking
variable "vnet_name" {
  description = "Name of the virtual network"
  type        = string
  default     = "vnet-churn-ml-prod"
}

variable "vnet_address_space" {
  description = "Address space for the virtual network"
  type        = list(string)
  default     = ["10.0.0.0/16"]
}

variable "subnet_address_prefixes" {
  description = "Address prefixes for subnets"
  type        = map(string)
  default = {
    ml_subnet  = "10.0.1.0/24"
    api_subnet = "10.0.2.0/24"
    aks_subnet = "10.0.3.0/24"
  }
}

# Security
variable "allowed_ip_ranges" {
  description = "List of IP ranges allowed to access resources"
  type        = list(string)
  default     = ["0.0.0.0/0"]  # Update with your actual IP ranges
}

# Tags
variable "common_tags" {
  description = "Common tags to apply to all resources"
  type        = map(string)
  default = {
    Project     = "ChurnML"
    Environment = "Production"
    Owner       = "ML-Team"
    CostCenter  = "ML-Analytics"
    Purpose     = "CustomerChurnPrediction"
  }
}

# Cost management
variable "auto_shutdown_enabled" {
  description = "Enable auto-shutdown for compute instances"
  type        = bool
  default     = true
}

variable "shutdown_time" {
  description = "Time to auto-shutdown compute instances (24-hour format)"
  type        = string
  default     = "22:00"
}

# Backup and retention
variable "backup_retention_days" {
  description = "Number of days to retain backups"
  type        = number
  default     = 30
}

variable "enable_versioning" {
  description = "Enable versioning for storage containers"
  type        = bool
  default     = true
}

# Feature flags
variable "enable_monitoring" {
  description = "Enable advanced monitoring and alerting"
  type        = bool
  default     = true
}

variable "enable_private_endpoints" {
  description = "Enable private endpoints for services"
  type        = bool
  default     = false
}

variable "enable_diagnostic_logs" {
  description = "Enable diagnostic logging for all services"
  type        = bool
  default     = true
}

# Data residency
variable "data_residency_location" {
  description = "Location for data residency compliance"
  type        = string
  default     = "United States"
}

# Scaling
variable "enable_auto_scaling" {
  description = "Enable auto-scaling for compute resources"
  type        = bool
  default     = true
}

variable "min_replicas" {
  description = "Minimum number of API replicas"
  type        = number
  default     = 1
}

variable "max_replicas" {
  description = "Maximum number of API replicas"
  type        = number
  default     = 10
}