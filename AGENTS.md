# Codex Agent Notes

## Purpose
- Lightweight extension repo for tree-semantic and hierarchy-aware training with `nnUNet v2`.
- The repo does not vendor nnU-Net. Extension modules are copied into an installed `nnunetv2` package when used.

## Key Files
- `training/loss/treesemantic.py`: tree-weighted cross-entropy and CE+Dice loss code.
- `training/loss/treewasserstein.py`: Wasserstein distance-based loss and tree distance utilities.
- `training/nnUNetTrainer/network_training/`: custom nnU-Net trainer classes that wire the losses into training.
- `hierarchy/config.py`: `Reader` for nested label hierarchy JSON/dicts and label/node mappings.
- `hierarchy/utils/utils.py`: hierarchy graph, adjacency, probability, and edge-list helpers.
- `tests/test_tree_losses.py`: focused unit tests using local nnU-Net shims instead of requiring a full nnU-Net install.
- `scripts/generate_wbp_paper_assets.py`: regenerates WBP paper tables/figures from nnU-Net outputs for the `Frontiers-in-AI` repo.
- `scripts/generate_wbp_subject_metrics.py`: regenerates subject-level WBP Dice/NSD CSVs from retained predictions and labels.

## Setup and Commands
- Suggested environment from `README.md`: `python3.11 -m venv nnunet_env`, install CUDA PyTorch, then `pip install git+https://github.com/MIC-DKFZ/nnUNet.git`.
- Copy extension files into the installed nnU-Net tree as documented in `README.md`.
- Required nnU-Net env vars for real training/inference: `nnUNet_raw` and `nnUNet_results`.
- Run unit tests with `pytest tests/test_tree_losses.py`.
- Regenerate subject-level WBP metric CSVs with `python scripts/generate_wbp_subject_metrics.py --output-dir outputs`.
- Verify copied trainer import with:
  `python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerWassersteinLoss import nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring; print('Success!')"`

## Data Conventions
- nnU-Net input images need channel suffixes such as `_0000.nii.gz`.
- Example WBP dataset IDs/names used by scripts: `2154`/`Dataset2154_mind_remap`, `3062`/`Dataset3062_mindaomic_remap`, `3072`/`Dataset3072_mindixi_remap`.
- Label hierarchies are nested dictionaries/JSON with a top-level `Label mapping`; primitive leaves are class indices.
- `Reader.presence_validation()` is only enabled for dataset name `Phase_two` and expects consecutive class indices.

## Gotchas
- Tests deliberately shim minimal `nnunetv2` modules; passing tests does not prove integration with a real nnU-Net installation.
- Some hierarchy utilities assume tree depths and label/node indices are consistent; validate hierarchy JSON before using it for training.
- `scripts/generate_wbp_paper_assets.py` is now limited to WBP paper tables/figures; subject-level CSV generation lives in `scripts/generate_wbp_subject_metrics.py`.
- WBP asset and subject-metric scripts import optional plotting/imaging dependencies lazily but need real nnU-Net output directories for full generation.
- Avoid committing local data/results: `.gitignore` excludes `nnUNet_raw/`, `nnUNet_preprocessed/`, `nnUNet_results/`, `nnunet_env/`, caches, and editor state.

## Editing Guidance
- Keep changes local to extension modules unless the user asks for paper assets or manuscript updates.
- Preserve compatibility with nnU-Net v2 import paths used in the README copy instructions.
- Add or update focused tests in `tests/test_tree_losses.py` for loss math, shape handling, or hierarchy edge cases.
- Do not rewrite generated paper outputs from this repo unless explicitly regenerating assets for `/home/jwang/Frontiers-in-AI`.
