output "documents_bucket_name" {
  description = "Set this as S3_BUCKET for the app."
  value       = aws_s3_bucket.documents.bucket
}

output "documents_bucket_arn" {
  value = aws_s3_bucket.documents.arn
}
