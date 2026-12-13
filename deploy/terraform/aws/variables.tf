variable "region" {
  type    = string
  default = "us-east-1"
}

variable "name" {
  type    = string
  default = "sqlpilot"
}

variable "container_cpu" {
  type    = number
  default = 1024
}

variable "container_memory" {
  type    = number
  default = 2048
}

variable "desired_count" {
  type    = number
  default = 1
}

variable "budget_limit_usd" {
  type    = number
  default = 5
}

variable "budget_email" {
  type = string
}

variable "allowed_cidr" {
  type        = string
  description = "CIDR allowed to reach port 8000 on the public task."
}

variable "enable_sagemaker" {
  type    = bool
  default = false
}

variable "sagemaker_image" {
  type    = string
  default = null
}

variable "sagemaker_artifact" {
  type    = string
  default = "sagemaker/model.tar.gz"
}
