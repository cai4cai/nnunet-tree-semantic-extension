#!/usr/bin/env bash
set -euo pipefail

DGX_USER="${USER:-$(id -un)}"
REPO_DIR="${REPO_DIR:-/nfs/home/${DGX_USER}/nnunet-tree-semantic-extension}"
NNUNET_ROOT="${NNUNET_ROOT:-/nfs/home/${DGX_USER}/nnunet}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs}"
WBP_METRIC_WORKERS="${WBP_METRIC_WORKERS:-8}"

export NNUNET_ROOT
export nnUNet_raw="${nnUNet_raw:-${NNUNET_ROOT}/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-${NNUNET_ROOT}/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-${NNUNET_ROOT}/nnUNet_results}"

cd "${REPO_DIR}"

python scripts/generate_wbp_subject_metrics.py \
  --nnunet-root "${NNUNET_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --metrics dice,nsd \
  --workers "${WBP_METRIC_WORKERS}"
