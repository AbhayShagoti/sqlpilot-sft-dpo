output "ecr_repository_url" {
  value = aws_ecr_repository.model.repository_url
}

output "artifacts_bucket" {
  value = aws_s3_bucket.artifacts.bucket
}

output "ecs_cluster" {
  value = aws_ecs_cluster.api.name
}

output "ecs_service" {
  value = aws_ecs_service.api.name
}
