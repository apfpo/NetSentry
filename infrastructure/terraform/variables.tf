variable "subscription_id" {
  description = "Azure subscription ID"
  type        = string
  sensitive   = true
}

variable "location" {
  description = "Azure region for NetSentry resources"
  type        = string
  default     = "westeurope"
}

variable "container_image" {
  description = "Full container image reference"
  type        = string

  validation {
    condition     = length(trimspace(var.container_image)) > 0
    error_message = "Container image cannot be empty."
  }
}
