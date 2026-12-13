terraform {
  required_version = ">= 1.8"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

variable "name" { type = string }
variable "image" { type = string }
variable "bucket" { type = string }
variable "artifact" { type = string }

data "aws_partition" "current" {}

resource "aws_iam_role" "model" {
  name_prefix = "${var.name}-sagemaker-"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "sagemaker.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "read_model" {
  role = aws_iam_role.model.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["s3:GetObject"]
      Resource = "arn:${data.aws_partition.current.partition}:s3:::${var.bucket}/${var.artifact}"
    }]
  })
}

resource "aws_sagemaker_model" "api" {
  name               = var.name
  execution_role_arn = aws_iam_role.model.arn
  primary_container {
    image          = var.image
    model_data_url = "s3://${var.bucket}/${var.artifact}"
  }
  depends_on = [aws_iam_role_policy.read_model]
}

resource "aws_sagemaker_endpoint_configuration" "api" {
  name = var.name
  production_variants {
    variant_name           = "primary"
    model_name             = aws_sagemaker_model.api.name
    initial_instance_count = 1
    instance_type          = "ml.m5.large"
  }
}

resource "aws_sagemaker_endpoint" "api" {
  name                 = var.name
  endpoint_config_name = aws_sagemaker_endpoint_configuration.api.name
}
