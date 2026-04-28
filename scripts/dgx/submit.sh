#!/usr/bin/env bash
set -euo pipefail

DGX_USER="${USER:-$(id -un)}"
JOB_NAME="${JOB_NAME:-wbp-subject-metrics}"
PROJECT="${PROJECT:-${DGX_USER}}"
IMAGE_TAG="${IMAGE_TAG:-aicregistry:5000/${DGX_USER}:nnunet-wbp-metrics}"
RUN_SCRIPT="${RUN_SCRIPT:-/nfs/home/${DGX_USER}/nnunet-tree-semantic-extension/scripts/dgx/run_wbp_subject_metrics.sh}"
GPU_COUNT="${GPU_COUNT:-0}"

runai submit \
  --name "${JOB_NAME}" \
  --image "${IMAGE_TAG}" \
  --run-as-user \
  --gpu "${GPU_COUNT}" \
  --cpu 16 \
  --project "${PROJECT}" \
  --volume /nfs:/nfs \
  --backoff-limit 1 \
  --large-shm \
  --command -- bash "${RUN_SCRIPT}"
