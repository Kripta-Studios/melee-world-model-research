#!/usr/bin/env bash
set -Eeuo pipefail
volume_id=${1:?volume id required}
dest=${2:?destination required}
prefix=${3:-w1_pair}
export AWS_CONFIG_FILE=/mnt/d/melee-data/runpod_auth/aws_config
export AWS_PAGER="" AWS_EC2_METADATA_DISABLED=true
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
aws="$HOME/.local/share/melee-aws/bin/aws"
endpoint=https://s3api-eu-cz-1.runpod.io
mkdir -p "$dest"
"$aws" --profile runpod-volume --region eu-cz-1 --endpoint-url "$endpoint" \
  s3 cp "s3://$volume_id/$prefix/results" "$dest" --recursive --only-show-errors
