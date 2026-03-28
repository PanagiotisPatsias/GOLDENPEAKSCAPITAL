terraform {
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.80"
    }
  }
}

provider "azurerm" {
  features {}
}

variable "location" {
  default = "westeurope"
}

variable "project_name" {
  default = "baseload"
}

# ── resource group ──

resource "azurerm_resource_group" "rg" {
  name     = "rg-${var.project_name}-prod"
  location = var.location
}

# ── blob storage (raw telemetry data) ──

resource "azurerm_storage_account" "storage" {
  name                     = "${var.project_name}data"
  resource_group_name      = azurerm_resource_group.rg.name
  location                 = azurerm_resource_group.rg.location
  account_tier             = "Standard"
  account_replication_type = "LRS"
}

resource "azurerm_storage_container" "raw" {
  name                  = "raw-telemetry"
  storage_account_name  = azurerm_storage_account.storage.name
  container_access_type = "private"
}

resource "azurerm_storage_container" "results" {
  name                  = "optimization-results"
  storage_account_name  = azurerm_storage_account.storage.name
  container_access_type = "private"
}

# ── azure data explorer (ADX) cluster ──

resource "azurerm_kusto_cluster" "adx" {
  name                = "${var.project_name}-adx"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name

  sku {
    name     = "Dev(No SLA)_Standard_E2a_v4"
    capacity = 1
  }
}

resource "azurerm_kusto_database" "energy" {
  name                = "energy_analytics"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  cluster_name        = azurerm_kusto_cluster.adx.name

  hot_cache_period   = "P7D"
  soft_delete_period = "P365D"
}

# ── ADX tables (created via kusto script) ──

resource "azurerm_kusto_script" "tables" {
  name                               = "create-tables"
  database_id                        = azurerm_kusto_database.energy.id
  continue_on_errors_enabled         = false
  script_content                     = <<-KQL
    .create-merge table HourlyTelemetry (
      Timestamp: datetime,
      AssetType: string,
      ProductionMWh: real,
      CapacityMW: real,
      CapacityFactor: real
    )

    .create-merge table OptimizationResults (
      RunTimestamp: datetime,
      SolarFraction: real,
      WindFraction: real,
      SolarMW: real,
      WindMW: real,
      BaseloadMW: real,
      CurtailmentPct: real,
      DeliveryRatio: real,
      CV: real,
      MaxCurtailmentBudget: real
    )

    .create-merge table DataQuality (
      RunTimestamp: datetime,
      SolarHours: int,
      WindHours: int,
      SolarCF: real,
      WindCF: real,
      NegativesClamped: int,
      NaNsInterpolated: int,
      PearsonR: real,
      IsSignificant: bool
    )
  KQL
}

# ── azure container registry ──

resource "azurerm_container_registry" "acr" {
  name                = "${var.project_name}acr"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  sku                 = "Basic"
  admin_enabled       = false
}

# ── outputs ──

output "storage_account_name" {
  value = azurerm_storage_account.storage.name
}

output "adx_cluster_uri" {
  value = azurerm_kusto_cluster.adx.uri
}

output "adx_database" {
  value = azurerm_kusto_database.energy.name
}

output "acr_login_server" {
  value = azurerm_container_registry.acr.login_server
}
