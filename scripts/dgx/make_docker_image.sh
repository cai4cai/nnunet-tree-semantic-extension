#!/usr/bin/env bash
set -euo pipefail

DGX_USER="${USER:-$(id -un)}"
IMAGE_TAG="${IMAGE_TAG:-aicregistry:5000/${DGX_USER}:nnunet-wbp-metrics}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd "${REPO_ROOT}"

docker build . -f Dockerfile \
  --tag "${IMAGE_TAG}" \
  --network=host \
  --build-arg USER_ID="$(id -u)" \
  --build-arg GROUP_ID="$(id -g)" \
  --build-arg USER="${DGX_USER}" \
  --build-arg TORCH_INDEX_URL="${TORCH_INDEX_URL}"

docker push "${IMAGE_TAG}"
docker images "${IMAGE_TAG}"
