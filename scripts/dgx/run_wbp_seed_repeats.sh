#!/usr/bin/env bash
set -euo pipefail

DGX_USER="${USER:-$(id -un)}"
REPO_DIR="${REPO_DIR:-/nfs/home/${DGX_USER}/nnunet-tree-semantic-extension}"
NNUNET_ROOT="${NNUNET_ROOT:-/nfs/home/${DGX_USER}/nnunet}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs/repeated_runs}"
PROJECT="${PROJECT:-${DGX_USER}}"
IMAGE_TAG="${IMAGE_TAG:-aicregistry:5000/${DGX_USER}:nnunet-wbp-metrics}"
RUN_SCRIPT="${RUN_SCRIPT:-${REPO_DIR}/scripts/dgx/run_wbp_seed_repeats.sh}"
ACTION="${ACTION:-submit}"
FOLD="${FOLD:-0}"
CONFIGURATION="${CONFIGURATION:-3d_fullres}"
CHECKPOINT="${CHECKPOINT:-checkpoint_final.pth}"

export NNUNET_ROOT
export nnUNet_raw="${NNUNET_RAW:-${NNUNET_ROOT}/nnUNet_raw}"
export nnUNet_preprocessed="${NNUNET_PREPROCESSED:-${NNUNET_ROOT}/nnUNet_preprocessed}"
export nnUNet_results="${NNUNET_RESULTS:-${NNUNET_ROOT}/nnUNet_results}"
export nnUNet_compile="${NNUNET_COMPILE:-false}"

TRAIN_IDS=(2154 3062 3072)
SEEDS=(0 1)
TEST_DATASETS=(
  Dataset2154_mind_remap
  Dataset3062_mindaomic_remap
  Dataset3072_mindixi_remap
)
TRAINERS=(
  nnUNetTrainerBaselineLossNoMirroring
  nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring
  nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring
)

dataset_name_for_id() {
  case "$1" in
    2154) printf '%s\n' "Dataset2154_mind_remap" ;;
    3062) printf '%s\n' "Dataset3062_mindaomic_remap" ;;
    3072) printf '%s\n' "Dataset3072_mindixi_remap" ;;
    *) printf 'unknown train id: %s\n' "$1" >&2; return 1 ;;
  esac
}

method_for_trainer() {
  case "$1" in
    nnUNetTrainerBaselineLossNoMirroring) printf '%s\n' "L_seg" ;;
    nnUNetTrainerTreeWeightedCE_plus_DiceLoss_6LevelHierarchy_NoMirroring) printf '%s\n' "L_twce+seg" ;;
    nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring) printf '%s\n' "L_wass+seg" ;;
    *) printf 'unknown trainer: %s\n' "$1" >&2; return 1 ;;
  esac
}

append_csv_row() {
  local path="$1"
  local header="$2"
  local row="$3"
  mkdir -p "$(dirname "${path}")"
  (
    flock 9
    if [[ ! -f "${path}" ]]; then
      printf '%s\n' "${header}" > "${path}"
    fi
    printf '%s\n' "${row}" >> "${path}"
  ) 9>"${path}.lock"
}

case_ids() {
  local dir="$1"
  find "${dir}" -maxdepth 1 -type f -name '*.nii.gz' -printf '%f\n' | sed 's/\.nii\.gz$//' | sort
}

join_items() {
  paste -sd ';' -
}

check_prediction_completeness() {
  local seed="$1"
  local train_id="$2"
  local test_dataset="$3"
  local method="$4"
  local trainer="$5"
  local label_dir="${nnUNet_raw}/${test_dataset}/labelsTs"
  local prediction_dir="${nnUNet_raw}/${test_dataset}/labelsTs_predicted_${train_id}_seed_${seed}/${trainer}"
  local labels_file predictions_file missing_file extra_file
  labels_file="$(mktemp)"
  predictions_file="$(mktemp)"
  missing_file="$(mktemp)"
  extra_file="$(mktemp)"
  trap 'rm -f "${labels_file}" "${predictions_file}" "${missing_file}" "${extra_file}"' RETURN

  case_ids "${label_dir}" > "${labels_file}"
  case_ids "${prediction_dir}" > "${predictions_file}"
  comm -23 "${labels_file}" "${predictions_file}" > "${missing_file}"
  comm -13 "${labels_file}" "${predictions_file}" > "${extra_file}"

  local n_labels n_predictions missing extra status
  n_labels="$(wc -l < "${labels_file}" | tr -d ' ')"
  n_predictions="$(wc -l < "${predictions_file}" | tr -d ' ')"
  missing="$(join_items < "${missing_file}")"
  extra="$(join_items < "${extra_file}")"
  status="complete"
  if [[ -n "${missing}" || -n "${extra}" ]]; then
    status="incomplete"
  fi

  append_csv_row \
    "${OUTPUT_DIR}/wbp_seed_prediction_completeness.csv" \
    "seed,train_id,test_dataset,method,trainer,n_labels,n_predictions,missing_predictions,extra_predictions,status" \
    "${seed},${train_id},${test_dataset},${method},${trainer},${n_labels},${n_predictions},${missing},${extra},${status}"

  [[ "${status}" == "complete" ]]
}

submit_jobs() {
  for seed in "${SEEDS[@]}"; do
    for train_id in "${TRAIN_IDS[@]}"; do
      local job_name="wbp-seed-${seed}-train-${train_id}"
      runai submit \
        --name "${job_name}" \
        --image "${IMAGE_TAG}" \
        --run-as-user \
        --gpu 1 \
        --cpu 16 \
        --project "${PROJECT}" \
        --volume /nfs:/nfs \
        --backoff-limit 1 \
        --large-shm \
        --environment "ACTION=worker" \
        --environment "SEED=${seed}" \
        --environment "TRAIN_ID=${train_id}" \
        --environment "REPO_DIR=${REPO_DIR}" \
        --environment "NNUNET_ROOT=${NNUNET_ROOT}" \
        --environment "OUTPUT_DIR=${OUTPUT_DIR}" \
        --command -- bash "${RUN_SCRIPT}"
    done
  done
}

run_worker() {
  local seed="${SEED:?SEED is required for ACTION=worker}"
  local train_id="${TRAIN_ID:?TRAIN_ID is required for ACTION=worker}"
  local train_dataset
  train_dataset="$(dataset_name_for_id "${train_id}")"

  cd "${REPO_DIR}"
  mkdir -p "${OUTPUT_DIR}"
  export PYTHONHASHSEED="${seed}"
  export NNUNET_RANDOM_SEED="${seed}"
  export nnUNet_results="${nnUNet_results}/seed_${seed}"

  for trainer in "${TRAINERS[@]}"; do
    local method checkpoint_path
    method="$(method_for_trainer "${trainer}")"
    checkpoint_path="${nnUNet_results}/${train_dataset}/${trainer}__nnUNetPlans__${CONFIGURATION}/fold_${FOLD}/${CHECKPOINT}"

    nnUNetv2_train "${train_id}" "${CONFIGURATION}" "${FOLD}" -tr "${trainer}"

    for test_dataset in "${TEST_DATASETS[@]}"; do
      local prediction_dir status notes
      prediction_dir="${nnUNet_raw}/${test_dataset}/labelsTs_predicted_${train_id}_seed_${seed}/${trainer}"
      mkdir -p "${prediction_dir}"
      nnUNetv2_predict \
        -i "${nnUNet_raw}/${test_dataset}/imagesTs" \
        -o "${prediction_dir}" \
        -d "${train_id}" \
        -c "${CONFIGURATION}" \
        -f "${FOLD}" \
        -tr "${trainer}" \
        -chk "${CHECKPOINT}"

      status="complete"
      notes=""
      if ! check_prediction_completeness "${seed}" "${train_id}" "${test_dataset}" "${method}" "${trainer}"; then
        status="incomplete"
        notes="prediction case IDs do not match labelsTs"
      fi
      append_csv_row \
        "${OUTPUT_DIR}/wbp_seed_run_manifest.csv" \
        "seed,train_id,train_dataset,test_dataset,method,trainer,checkpoint,prediction_dir,status,notes" \
        "${seed},${train_id},${train_dataset},${test_dataset},${method},${trainer},${checkpoint_path},${prediction_dir},${status},${notes}"
      [[ "${status}" == "complete" ]]
    done
  done
}

generate_metrics() {
  cd "${REPO_DIR}"
  for seed in "${SEEDS[@]}"; do
    python scripts/generate_wbp_subject_metrics.py \
      --nnunet-root "${NNUNET_ROOT}" \
      --nnunet-results "${nnUNet_results}/seed_${seed}" \
      --output-dir "${OUTPUT_DIR}" \
      --metrics dice,nsd \
      --seed-label "${seed}" \
      --prediction-folder-template 'labelsTs_predicted_{train_id}_seed_{seed}/{trainer}'
  done
}

merge_metrics() {
  generate_metrics
  python scripts/merge_wbp_repeated_seed_metrics.py --output-dir "${OUTPUT_DIR}" --seeds "0,1"
  python scripts/generate_wbp_paired_sample_tests.py \
    --subject-metrics "${OUTPUT_DIR}/wbp_subject_metrics_repeated_seeds.csv" \
    --output-csv "${OUTPUT_DIR}/wbp_paired_sample_tests_repeated_seeds.csv" \
    --output-tex /home/jwang/Frontiers-in-AI/table/wbp_paired_sample_tests_repeated_seeds.tex
}

case "${ACTION}" in
  submit) submit_jobs ;;
  worker) run_worker ;;
  metrics) generate_metrics ;;
  merge) merge_metrics ;;
  *) printf 'unknown ACTION: %s\n' "${ACTION}" >&2; exit 2 ;;
esac
