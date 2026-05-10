#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DGX_USER="${USER:-$(id -un)}"

NNUNET_ROOT="${NNUNET_ROOT:-/nfs/home/${DGX_USER}/nnunet}"
NNUNET_RAW="${NNUNET_RAW:-${NNUNET_ROOT}/nnUNet_raw}"
NNUNET_PREPROCESSED="${NNUNET_PREPROCESSED:-${NNUNET_ROOT}/nnUNet_preprocessed}"
NNUNET_RESULTS="${NNUNET_RESULTS:-${NNUNET_ROOT}/nnUNet_results}"
TRAIN_ID="${TRAIN_ID:-3062}"
TRAIN_DATASET="${TRAIN_DATASET:-Dataset3062_mindaomic_remap}"
TEST_DATASET="${TEST_DATASET:-Dataset2154_mind_remap}"
FOLD="${FOLD:-0}"
CONFIG="${CONFIG:-3d_fullres}"
MODE="${MODE:-plan}"
CHECKPOINT="${CHECKPOINT:-checkpoint_final.pth}"
MANIFEST="${MANIFEST:-${REPO_DIR}/outputs/priority1/wbp_priority1_representative_manifest.csv}"
NNUNET_OVERLAY_PARENT="${NNUNET_OVERLAY_PARENT:-/tmp/nnunetv2_priority1_overlay}"
METHODS="${METHODS:-}"
NNUNET_COMPILE="${NNUNET_COMPILE:-false}"

export NNUNET_ROOT
export NNUNET_RAW
export NNUNET_PREPROCESSED
export NNUNET_RESULTS
export nnUNet_raw="${NNUNET_RAW}"
export nnUNet_preprocessed="${NNUNET_PREPROCESSED}"
export nnUNet_results="${NNUNET_RESULTS}"
export nnUNet_compile="${NNUNET_COMPILE}"

case "${MODE}" in
  plan | run) ;;
  *)
    echo "ERROR: MODE must be 'plan' or 'run', got '${MODE}'." >&2
    exit 2
    ;;
esac

if [[ -z "${INSTALL_EXTENSIONS+x}" ]]; then
  if [[ "${MODE}" == "run" ]]; then
    INSTALL_EXTENSIONS="1"
  else
    INSTALL_EXTENSIONS="0"
  fi
fi

case "${INSTALL_EXTENSIONS}" in
  0 | 1) ;;
  *)
    echo "ERROR: INSTALL_EXTENSIONS must be '0' or '1', got '${INSTALL_EXTENSIONS}'." >&2
    exit 2
    ;;
esac

if [[ "${MODE}" == "run" && ! -d /nfs && "${ALLOW_NON_DGX_RUN:-0}" != "1" ]]; then
  echo "ERROR: MODE=run is intended for DGX. Set ALLOW_NON_DGX_RUN=1 to override." >&2
  exit 2
fi

quote_cmd() {
  local quoted=()
  local arg
  for arg in "$@"; do
    quoted+=("$(printf "%q" "${arg}")")
  done
  printf "%s\n" "${quoted[*]}"
}

run_or_print() {
  echo "+ $(quote_cmd "$@")"
  if [[ "${MODE}" == "run" ]]; then
    "$@"
  fi
}

method_enabled() {
  local method="$1"
  case ",${METHODS}," in
    *",${method},"*) return 0 ;;
    *) return 1 ;;
  esac
}

csv_escape() {
  local value="${1//\"/\"\"}"
  printf '"%s"' "${value}"
}

write_manifest_row() {
  local method="$1"
  local trainer="$2"
  local prediction_dir="$3"
  local status="$4"
  local notes="$5"

  {
    csv_escape "${method}"
    printf ","
    csv_escape "${trainer}"
    printf ","
    csv_escape "${TRAIN_ID}"
    printf ","
    csv_escape "${TRAIN_DATASET}"
    printf ","
    csv_escape "${TEST_DATASET}"
    printf ","
    csv_escape "${FOLD}"
    printf ","
    csv_escape "${CONFIG}"
    printf ","
    csv_escape "${CHECKPOINT}"
    printf ","
    csv_escape "${prediction_dir}"
    printf ","
    csv_escape "${status}"
    printf ","
    csv_escape "${notes}"
    printf "\n"
  } >> "${MANIFEST}"
}

copy_extensions_into_nnunet() {
  local nnunet_path
  nnunet_path="$(python -c "import nnunetv2; print(nnunetv2.__path__[0])")"
  local target_path="${nnunet_path}"

  if [[ ! -w "${nnunet_path}" ]]; then
    target_path="${NNUNET_OVERLAY_PARENT}/nnunetv2"
    echo "Installed nnU-Net path is not writable; creating overlay at ${target_path}"
    rm -rf "${NNUNET_OVERLAY_PARENT}"
    mkdir -p "${NNUNET_OVERLAY_PARENT}"
    cp -a "${nnunet_path}" "${target_path}"
    export PYTHONPATH="${NNUNET_OVERLAY_PARENT}${PYTHONPATH:+:${PYTHONPATH}}"
  fi

  echo "Copying extension files into ${target_path}"
  mkdir -p "${target_path}/training/hierarchy/utils"
  mkdir -p "${target_path}/training/loss"
  mkdir -p "${target_path}/training/nnUNetTrainer/network_training"

  cp "${REPO_DIR}/hierarchy/__init__.py" "${target_path}/training/hierarchy/"
  cp "${REPO_DIR}/hierarchy/config.py" "${target_path}/training/hierarchy/"
  cp "${REPO_DIR}/hierarchy/utils/__init__.py" "${target_path}/training/hierarchy/utils/"
  cp "${REPO_DIR}/hierarchy/utils/utils.py" "${target_path}/training/hierarchy/utils/"
  cp "${REPO_DIR}"/training/loss/*.py "${target_path}/training/loss/"
  cp "${REPO_DIR}"/training/nnUNetTrainer/network_training/*.py \
    "${target_path}/training/nnUNetTrainer/network_training/"
}

verify_imports() {
  echo "Verifying priority-1 trainer imports"
  local gwdl_import="from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerGeneralizedWassersteinDiceLoss import nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring; print('GWDL import OK')"
  local hxe_import="from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerHierarchicalCrossEntropyLoss import nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring; print('HXE import OK')"
  local imports_checked=0

  if [[ "${MODE}" == "run" ]]; then
    if method_enabled "gwdl"; then
      python -c "${gwdl_import}"
      imports_checked=1
    fi
    if method_enabled "hxe"; then
      python -c "${hxe_import}"
      imports_checked=1
    fi
    if [[ "${imports_checked}" == "0" ]]; then
      echo "No methods selected; skipping trainer import checks."
    fi
    return
  fi

  if method_enabled "gwdl" && ! python -c "${gwdl_import}"; then
    echo "WARNING: GWDL trainer import failed in MODE=plan."
    echo "Install extensions explicitly with:"
    echo "+ $(quote_cmd env INSTALL_EXTENSIONS=1 MODE=plan bash "${BASH_SOURCE[0]}")"
  fi

  if method_enabled "hxe" && ! python -c "${hxe_import}"; then
    echo "WARNING: HXE trainer import failed in MODE=plan."
    echo "Install extensions explicitly with:"
    echo "+ $(quote_cmd env INSTALL_EXTENSIONS=1 MODE=plan bash "${BASH_SOURCE[0]}")"
  fi

  if ! method_enabled "gwdl" && ! method_enabled "hxe"; then
    echo "No methods selected; set METHODS=gwdl, METHODS=hxe, or METHODS=gwdl,hxe."
  fi
}

plan_or_run_baseline() {
  local method="$1"
  local trainer="$2"
  local prediction_dir="${NNUNET_RAW}/${TEST_DATASET}/labelsTs_predicted_${TRAIN_ID}/${trainer}"
  local images_ts="${NNUNET_RAW}/${TEST_DATASET}/imagesTs"
  local status="not_run"
  local notes="planned commands only; MODE=plan does not run training or inference"

  if [[ "${MODE}" == "run" ]]; then
    mkdir -p "${prediction_dir}"
    run_or_print nnUNetv2_train "${TRAIN_ID}" "${CONFIG}" "${FOLD}" -tr "${trainer}"
    run_or_print nnUNetv2_predict \
      -i "${images_ts}" \
      -o "${prediction_dir}" \
      -d "${TRAIN_ID}" \
      -c "${CONFIG}" \
      -f "${FOLD}" \
      -tr "${trainer}" \
      -chk "${CHECKPOINT}"
    status="executed"
    notes="training and prediction commands returned successfully"
  else
    echo
    echo "Representative ${method} training command:"
    echo "+ $(quote_cmd nnUNetv2_train "${TRAIN_ID}" "${CONFIG}" "${FOLD}" -tr "${trainer}")"
    echo "Representative ${method} prediction command:"
    echo "+ $(quote_cmd nnUNetv2_predict \
      -i "${images_ts}" \
      -o "${prediction_dir}" \
      -d "${TRAIN_ID}" \
      -c "${CONFIG}" \
      -f "${FOLD}" \
      -tr "${trainer}" \
      -chk "${CHECKPOINT}")"
  fi

  write_manifest_row "${method}" "${trainer}" "${prediction_dir}" "${status}" "${notes}"
}

main() {
  cd "${REPO_DIR}"
  mkdir -p "$(dirname "${MANIFEST}")"

  if [[ "${INSTALL_EXTENSIONS}" == "1" ]]; then
    copy_extensions_into_nnunet
  else
    echo "Skipping extension copy because MODE=${MODE} and INSTALL_EXTENSIONS=0."
  fi
  verify_imports

  printf "%s\n" \
    "method,trainer,train_id,train_dataset,test_dataset,fold,config,checkpoint,prediction_dir,status,notes" \
    > "${MANIFEST}"

  if method_enabled "gwdl"; then
    plan_or_run_baseline \
      "L_gwdl" \
      "nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring"
  fi
  if method_enabled "hxe"; then
    plan_or_run_baseline \
      "L_hxe+seg" \
      "nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring"
  fi

  echo
  echo "Manifest written to ${MANIFEST}"
  echo "Train dataset: ${TRAIN_DATASET}"
  echo "Test dataset: ${TEST_DATASET}"
  echo "Mode: ${MODE}"
  echo "Install extensions: ${INSTALL_EXTENSIONS}"
  echo "Methods: ${METHODS}"
  echo "nnUNet compile: ${nnUNet_compile}"
}

main "$@"
