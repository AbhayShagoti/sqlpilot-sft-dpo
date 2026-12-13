module "sagemaker" {
  source   = "./modules/sagemaker"
  count    = var.enable_sagemaker ? 1 : 0
  name     = var.name
  image    = var.sagemaker_image
  bucket   = aws_s3_bucket.artifacts.bucket
  artifact = var.sagemaker_artifact
}
