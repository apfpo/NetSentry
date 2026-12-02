terraform {
  backend "azurerm" {
    resource_group_name = "rg-netsentry-tfstate"
    container_name      = "tfstate"
    key                 = "netsentry.terraform.tfstate"
    use_azuread_auth    = true
    use_cli             = true
  }
}
