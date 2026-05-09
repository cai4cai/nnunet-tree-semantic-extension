#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  run_cross_dataset_evaluation.sh [--skip-predict] <source_dataset_name> <target_dataset_name> <trainer> <nnunet_root> [config] [fold]

Arguments:
  source_dataset_name  Training dataset name, for example Dataset2154_mind_remap.
  target_dataset_name  Test dataset name, for example Dataset3072_mindixi_remap.
  trainer              nnU-Net trainer class name.
  nnunet_root          Directory containing nnUNet_raw and nnUNet_results.
  config               nnU-Net configuration. Default: 3d_fullres.
  fold                 Fold to use. Default: 0.

Options:
  --skip-predict       Do not run nnUNetv2_predict; evaluate an existing prediction directory.

Environment:
  EVALUATOR_SCRIPT     Optional path to evaluate_leaf_nodes.py.
  OVERWRITE=1          Allow replacing an existing score_<source_id>.txt.
EOF
}

skip_predict=0
args=()
for arg in "$@"; do
  case "${arg}" in
    --skip-predict)
      skip_predict=1
      ;;
    *)
      args+=("${arg}")
      ;;
  esac
done

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ "${#args[@]}" -lt 4 || "${#args[@]}" -gt 6 ]]; then
  usage >&2
  exit 2
fi

source_dataset_name="${args[0]}"
target_dataset_name="${args[1]}"
trainer="${args[2]}"
nnunet_root="${args[3]%/}"
config="${args[4]:-3d_fullres}"
fold="${args[5]:-0}"
suffix="__nnUNetPlans__${config}"

dataset_id_from_name() {
  local dataset_name="$1"
  if [[ "${dataset_name}" =~ ^Dataset([0-9]+)_ ]]; then
    printf "%s\n" "${BASH_REMATCH[1]}"
    return
  fi
  echo "ERROR: dataset name must start with Dataset<id>_, got '${dataset_name}'." >&2
  exit 2
}

source_dataset_id="$(dataset_id_from_name "${source_dataset_name}")"
target_dataset_id="$(dataset_id_from_name "${target_dataset_name}")"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "${script_dir}/../.." && pwd)"
evaluator_script="${EVALUATOR_SCRIPT:-${repo_dir}/evaluation/evaluate_leaf_nodes.py}"

nnunet_raw="${nnunet_root}/nnUNet_raw"
nnunet_results="${nnunet_root}/nnUNet_results"
target_dataset_dir="${nnunet_raw}/${target_dataset_name}"
target_images_dir="${target_dataset_dir}/imagesTs"
target_labels_dir="${target_dataset_dir}/labelsTs"
prediction_dir="${target_dataset_dir}/labelsTs_predicted_${source_dataset_id}/${trainer}"
score_dir="${nnunet_results}/${target_dataset_name}/${trainer}${suffix}"
score_file="${score_dir}/score_${source_dataset_id}.txt"

if [[ ! -d "${nnunet_raw}" ]]; then
  echo "ERROR: missing nnUNet_raw directory: ${nnunet_raw}" >&2
  exit 2
fi
if [[ ! -d "${nnunet_results}" ]]; then
  echo "ERROR: missing nnUNet_results directory: ${nnunet_results}" >&2
  exit 2
fi
if [[ ! -d "${target_images_dir}" ]]; then
  echo "ERROR: missing target imagesTs directory: ${target_images_dir}" >&2
  exit 2
fi
if [[ ! -d "${target_labels_dir}" ]]; then
  echo "ERROR: missing target labelsTs directory: ${target_labels_dir}" >&2
  exit 2
fi
if [[ ! -f "${evaluator_script}" ]]; then
  echo "ERROR: missing evaluator script: ${evaluator_script}" >&2
  exit 2
fi
if [[ "${skip_predict}" == "1" && ! -d "${prediction_dir}" ]]; then
  echo "ERROR: --skip-predict was set but prediction directory is missing: ${prediction_dir}" >&2
  exit 2
fi
if [[ -e "${score_file}" && "${OVERWRITE:-0}" != "1" ]]; then
  echo "ERROR: score file already exists: ${score_file}" >&2
  echo "Set OVERWRITE=1 to replace it." >&2
  exit 2
fi

export nnUNet_raw="${nnunet_raw}"
export nnUNet_results="${nnunet_results}"

mkdir -p "${prediction_dir}" "${score_dir}"

echo "Source dataset: ${source_dataset_name} (${source_dataset_id})"
echo "Target dataset: ${target_dataset_name} (${target_dataset_id})"
echo "Trainer: ${trainer}"
echo "nnU-Net root: ${nnunet_root}"
echo "Prediction dir: ${prediction_dir}"
echo "Score file: ${score_file}"
echo "Skip predict: ${skip_predict}"

if [[ "${skip_predict}" == "0" ]]; then
  nnUNetv2_predict \
    -i "${target_images_dir}" \
    -o "${prediction_dir}" \
    -d "${source_dataset_id}" \
    -c "${config}" \
    -tr "${trainer}" \
    --disable_tta \
    -f "${fold}"
else
  echo "Skipping nnUNetv2_predict; using existing predictions."
fi

python "${evaluator_script}" \
  "${target_labels_dir}" \
  "${prediction_dir}" \
  "${score_dir}" \
  > "${score_file}"
