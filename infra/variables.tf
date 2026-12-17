variable "region" {
  description = "AWS region for everything in this project."
  type        = string
  default     = "eu-west-1"
}

variable "documents_bucket_name" {
  description = "Globally unique name for the bucket that stores rendered CVs and cover letters."
  type        = string
  default     = "ai-cv-docs-dartengineer"
}

variable "noncurrent_version_days" {
  description = "Days to keep old (overwritten or deleted) versions of documents before they expire."
  type        = number
  default     = 90
}
