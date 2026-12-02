variable "subscription_id" {
  description = "Azure subscription ID"
  type        = string
  sensitive   = true
}

variable "location" {
  description = "Azure region for NetSentry resources"
  type        = string
  default     = "polandcentral"
}

variable "container_image" {
  description = "Full container image reference"
  type        = string

  validation {
    condition     = length(trimspace(var.container_image)) > 0
    error_message = "Container image cannot be empty."
  }
}

variable "ghcr_username" {
  description = "GitHub username for GHCR authentication"
  type        = string
}

variable "ghcr_token" {
  description = "GitHub token with read:packages permission"
  type        = string
  sensitive   = true
}
