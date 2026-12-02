provider "azurerm" {
  features {}

  subscription_id = var.subscription_id
}

resource "azurerm_resource_group" "netsentry" {
  name     = "rg-netsentry-suml"
  location = "westeurope"

  tags = {
    project     = "NetSentry"
    environment = "development"
    managed_by  = "terraform"
  }
}

resource "azurerm_container_app_environment" "netsentry" {
  name                = "cae-netsentry-suml"
  location            = var.location
  resource_group_name = azurerm_resource_group.netsentry.name

  tags = {
    project     = "NetSentry"
    environment = "development"
    managed_by  = "terraform"
  }
}

resource "azurerm_container_app" "netsentry" {
  name                         = "ca-netsentry-suml"
  container_app_environment_id = azurerm_container_app_environment.netsentry.id
  resource_group_name          = azurerm_resource_group.netsentry.name
  revision_mode                = "Single"

  secret {
    name  = "ghcr-token"
    value = var.ghcr_token
  }

  registry {
    server               = "ghcr.io"
    username             = var.ghcr_username
    password_secret_name = "ghcr-token"
  }

  template {
    min_replicas = 0
    max_replicas = 1

    container {
      name   = "netsentry"
      image  = var.container_image
      cpu    = 0.5
      memory = "1Gi"

      env {
        name  = "PYTHONPATH"
        value = "/app"
      }
    }
  }

  ingress {
    external_enabled           = true
    target_port                = 8501
    allow_insecure_connections = false

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  tags = {
    project     = "NetSentry"
    environment = "development"
    managed_by  = "terraform"
  }

  lifecycle {
    ignore_changes = [
      template[0].container[0].image
    ]
  }
}
