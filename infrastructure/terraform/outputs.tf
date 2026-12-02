output "resource_group_name" {
  description = "NetSentry Azure resource group"
  value       = azurerm_resource_group.netsentry.name
}

output "container_app_environment_name" {
  description = "NetSentry Container Apps environment"
  value       = azurerm_container_app_environment.netsentry.name
}

output "container_app_name" {
  description = "NetSentry Container App name"
  value       = azurerm_container_app.netsentry.name
}

output "container_app_url" {
  description = "Stable HTTPS URL of the NetSentry application"
  value       = "https://${azurerm_container_app.netsentry.ingress[0].fqdn}"
}
