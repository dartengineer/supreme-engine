# Main infrastructure for the AI CV generator. State lives in the bucket created by infra/bootstrap/.
#
#   cd infra && AWS_PROFILE=dartengineer terraform init
#   AWS_PROFILE=dartengineer terraform plan
#   AWS_PROFILE=dartengineer terraform apply
#
# Credentials come from your AWS SSO login (aws sso login --profile dartengineer), never from keys in files.

terraform {
  required_version = ">= 1.10"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  backend "s3" {
    bucket       = "ai-cv-tfstate-dartengineer"
    key          = "ai-cv-generator/main.tfstate"
    region       = "eu-west-1"
    encrypt      = true
    use_lockfile = true # S3-native state locking (Terraform 1.10+): no DynamoDB table needed
  }
}

provider "aws" {
  region = var.region

  # Every resource gets these tags, so it's labelled and easy to find on the bill.
  default_tags {
    tags = {
      Project   = "ai-cv-generator"
      ManagedBy = "terraform"
    }
  }
}
