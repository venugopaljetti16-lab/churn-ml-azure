# Terraform configuration for Azure ML infrastructure
terraform {
  required_version = ">= 1.0"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.0"
    }
    azuread = {
      source  = "hashicorp/azuread"
      version = "~> 2.0"
    }
  }
  
  # Configure remote state (update backend configuration)
  backend "azurerm" {
    # resource_group_name  = "tfstate-rg"
    # storage_account_name = "tfstate-storage-account"
    # container_name       = "tfstate"
    # key                  = "churn-ml-azure.terraform.tfstate"
  }
}

# Configure Azure Provider
provider "azurerm" {
  features {
    key_vault {
      purge_soft_delete_on_destroy    = true
      recover_soft_deleted_key_vaults = true
    }
    resource_group {
      prevent_deletion_if_contains_resources = false
    }
  }
}

provider "azuread" {}

# Data sources for current configuration
data "azurerm_client_config" "current" {}
data "azuread_client_config" "current" {}

# Resource Group
resource "azurerm_resource_group" "main" {
  name     = var.resource_group_name
  location = var.location
  
  tags = var.common_tags
}

# Storage Account for ML workspace
resource "azurerm_storage_account" "ml_storage" {
  name                     = var.storage_account_name
  resource_group_name      = azurerm_resource_group.main.name
  location                 = azurerm_resource_group.main.location
  account_tier             = "Standard"
  account_replication_type = "LRS"
  account_kind            = "StorageV2"
  
  blob_properties {
    versioning_enabled = true
    
    delete_retention_policy {
      days = 7
    }
    
    container_delete_retention_policy {
      days = 7
    }
  }
  
  tags = var.common_tags
}

# Storage Container for data
resource "azurerm_storage_container" "data_container" {
  name                  = "churn-data"
  storage_account_name  = azurerm_storage_account.ml_storage.name
  container_access_type = "private"
}

# Storage Container for models
resource "azurerm_storage_container" "model_container" {
  name                  = "models"
  storage_account_name  = azurerm_storage_account.ml_storage.name
  container_access_type = "private"
}

# Key Vault for secrets
resource "azurerm_key_vault" "main" {
  name                = var.keyvault_name
  location            = azurerm_resource_group.main.location
  resource_group_name = azurerm_resource_group.main.name
  tenant_id           = data.azurerm_client_config.current.tenant_id
  sku_name           = "standard"
  
  purge_protection_enabled = false
  
  access_policy {
    tenant_id = data.azurerm_client_config.current.tenant_id
    object_id = data.azurerm_client_config.current.object_id
    
    secret_permissions = [
      "Get",
      "Set",
      "List",
      "Delete",
      "Purge"
    ]
  }
  
  tags = var.common_tags
}

# Application Insights for monitoring
resource "azurerm_application_insights" "main" {
  name                = var.app_insights_name
  location            = azurerm_resource_group.main.location
  resource_group_name = azurerm_resource_group.main.name
  application_type    = "web"
  
  tags = var.common_tags
}

# Container Registry for Docker images
resource "azurerm_container_registry" "main" {
  name                = var.container_registry_name
  resource_group_name = azurerm_resource_group.main.name
  location            = azurerm_resource_group.main.location
  sku                 = "Basic"
  admin_enabled       = true
  
  tags = var.common_tags
}

# Machine Learning Workspace
resource "azurerm_machine_learning_workspace" "main" {
  name                    = var.ml_workspace_name
  location                = azurerm_resource_group.main.location
  resource_group_name     = azurerm_resource_group.main.name
  application_insights_id = azurerm_application_insights.main.id
  key_vault_id           = azurerm_key_vault.main.id
  storage_account_id     = azurerm_storage_account.ml_storage.id
  container_registry_id  = azurerm_container_registry.main.id
  
  identity {
    type = "SystemAssigned"
  }
  
  public_network_access_enabled = var.public_network_access_enabled
  
  tags = var.common_tags
}

# ML Compute Cluster for training
resource "azurerm_machine_learning_compute_cluster" "cpu_cluster" {
  name                          = "cpu-cluster"
  location                      = azurerm_resource_group.main.location
  machine_learning_workspace_id = azurerm_machine_learning_workspace.main.id
  vm_priority                   = "Dedicated"
  vm_size                       = var.compute_instance_size
  
  scale_settings {
    min_node_count                       = 0
    max_node_count                       = var.max_compute_nodes
    scale_down_nodes_after_idle_duration = "PT2M" # 2 minutes
  }
  
  identity {
    type = "SystemAssigned"
  }
  
  tags = var.common_tags
}

# App Service Plan for API hosting
resource "azurerm_service_plan" "main" {
  name                = var.app_service_plan_name
  resource_group_name = azurerm_resource_group.main.name
  location            = azurerm_resource_group.main.location
  os_type            = "Linux"
  sku_name           = var.app_service_sku
  
  tags = var.common_tags
}

# Web App for API
resource "azurerm_linux_web_app" "api" {
  name                = var.web_app_name
  resource_group_name = azurerm_resource_group.main.name
  location            = azurerm_service_plan.main.location
  service_plan_id     = azurerm_service_plan.main.id
  
  site_config {
    always_on                         = true
    container_registry_use_managed_identity = true
    
    application_stack {
      docker_image     = "python"
      docker_image_tag = "3.10-slim"
    }
  }
  
  app_settings = {
    "WEBSITES_ENABLE_APP_SERVICE_STORAGE" = "false"
    "DOCKER_REGISTRY_SERVER_URL"         = "https://${azurerm_container_registry.main.login_server}"
    "DOCKER_REGISTRY_SERVER_USERNAME"    = azurerm_container_registry.main.admin_username
    "DOCKER_REGISTRY_SERVER_PASSWORD"    = azurerm_container_registry.main.admin_password
    "API_HOST"                           = "0.0.0.0"
    "API_PORT"                           = "8000"
    "LOG_LEVEL"                          = "INFO"
    "AZURE_ML_WORKSPACE"                 = azurerm_machine_learning_workspace.main.name
    "AZURE_RESOURCE_GROUP"               = azurerm_resource_group.main.name
  }
  
  identity {
    type = "SystemAssigned"
  }
  
  tags = var.common_tags
}

# Role assignments for ML workspace
resource "azurerm_role_assignment" "ml_workspace_contributor" {
  scope                = azurerm_machine_learning_workspace.main.id
  role_definition_name = "Contributor"
  principal_id         = azurerm_linux_web_app.api.identity[0].principal_id
}

resource "azurerm_role_assignment" "storage_blob_data_contributor" {
  scope                = azurerm_storage_account.ml_storage.id
  role_definition_name = "Storage Blob Data Contributor"
  principal_id         = azurerm_machine_learning_workspace.main.identity[0].principal_id
}

# Log Analytics Workspace for monitoring
resource "azurerm_log_analytics_workspace" "main" {
  name                = var.log_analytics_name
  location            = azurerm_resource_group.main.location
  resource_group_name = azurerm_resource_group.main.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
  
  tags = var.common_tags
}

# Store connection strings and secrets in Key Vault
resource "azurerm_key_vault_secret" "storage_connection_string" {
  name         = "storage-connection-string"
  value        = azurerm_storage_account.ml_storage.primary_connection_string
  key_vault_id = azurerm_key_vault.main.id
}

resource "azurerm_key_vault_secret" "app_insights_key" {
  name         = "app-insights-instrumentation-key"
  value        = azurerm_application_insights.main.instrumentation_key
  key_vault_id = azurerm_key_vault.main.id
}

resource "azurerm_key_vault_secret" "container_registry_username" {
  name         = "acr-username"
  value        = azurerm_container_registry.main.admin_username
  key_vault_id = azurerm_key_vault.main.id
}

resource "azurerm_key_vault_secret" "container_registry_password" {
  name         = "acr-password"
  value        = azurerm_container_registry.main.admin_password
  key_vault_id = azurerm_key_vault.main.id
}

# Optional: Azure Kubernetes Service for scalable API deployment
resource "azurerm_kubernetes_cluster" "main" {
  count               = var.deploy_aks ? 1 : 0
  name                = var.aks_cluster_name
  location            = azurerm_resource_group.main.location
  resource_group_name = azurerm_resource_group.main.name
  dns_prefix          = "${var.aks_cluster_name}-dns"
  
  default_node_pool {
    name       = "default"
    node_count = var.aks_node_count
    vm_size    = var.aks_vm_size
  }
  
  identity {
    type = "SystemAssigned"
  }
  
  network_profile {
    network_plugin = "kubenet"
  }
  
  tags = var.common_tags
}

# AKS to ACR role assignment
resource "azurerm_role_assignment" "aks_acr_pull" {
  count                = var.deploy_aks ? 1 : 0
  principal_id         = azurerm_kubernetes_cluster.main[0].kubelet_identity[0].object_id
  role_definition_name = "AcrPull"
  scope                = azurerm_container_registry.main.id
}