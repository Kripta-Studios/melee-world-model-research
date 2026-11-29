#!/usr/bin/env bash
set -Eeuo pipefail
volume_id=${1:?volume id required}
src=${2:-/mnt/d/melee-data/runpod_bundle/w1_pair_seed1}
prefix=${3:-w1_pair}
export AWS_CONFIG_FILE=/mnt/d/melee-data/runpod_auth/aws_config
export AWS_PAGER="" AWS_EC2_METADATA_DISABLED=true
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
aws="$HOME/.local/share/melee-aws/bin/aws"
endpoint=https://s3api-eu-cz-1.runpod.io
"$aws" --profile runpod-volume --region eu-cz-1 --endpoint-url "$endpoint" \
  s3 cp "$src" "s3://$volume_id/$prefix/bundle" --recursive --only-show-errors
"$aws" --profile runpod-volume --region eu-cz-1 --endpoint-url "$endpoint" \
  s3api list-objects-v2 --bucket "$volume_id" --prefix "$prefix/bundle/" \
  --query 'Contents[].{Key:Key,Size:Size,ETag:ETag}' --output json
