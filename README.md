# nnUNet Tree-Semantic Extension

Tree-semantic and hierarchy-aware training extensions for `nnUNet v2`, packaged as a lightweight add-on repository (without re-uploading the full `nnUNet` source).

## 1. Create Virtual Environment

```bash
python3.11 -m venv nnunet_env
source nnunet_env/bin/activate
```

## 2. Install Dependencies

```bash
# PyTorch with CUDA (adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# nnUNet v2
pip install git+https://github.com/MIC-DKFZ/nnUNet.git
```

## 3. Copy Extension Files into nnUNet

```bash
# Find nnUNet installation path
NNUNET_PATH=$(python -c "import nnunetv2; print(nnunetv2.__path__[0])")

# Create directories
mkdir -p "$NNUNET_PATH/training/hierarchy/utils"
mkdir -p "$NNUNET_PATH/training/nnUNetTrainer/network_training"

# Copy hierarchy module
cp hierarchy/__init__.py "$NNUNET_PATH/training/hierarchy/"
cp hierarchy/config.py "$NNUNET_PATH/training/hierarchy/"
cp hierarchy/utils/__init__.py "$NNUNET_PATH/training/hierarchy/utils/"
cp hierarchy/utils/utils.py "$NNUNET_PATH/training/hierarchy/utils/"

# Copy loss functions
cp training/loss/*.py "$NNUNET_PATH/training/loss/"

# Copy trainers
cp training/nnUNetTrainer/network_training/*.py "$NNUNET_PATH/training/nnUNetTrainer/network_training/"
```

## 4. Set Environment Variables

```bash
export nnUNet_raw="/path/to/nnUNet_raw"
export nnUNet_results="/path/to/nnUNet_results"
```

## 5. Download Pretrained Model

The pretrained `Dataset3062_mindaomic_remap` model is published on Hugging Face:

`https://hf.co/cai4cai/nnunet-tree-semantic-extension`

Clone or download that model repo and place the nested `nnUNet_results/` tree into your local `nnUNet_results` directory.

Example:

```bash
git clone git@hf.co:cai4cai/nnunet-tree-semantic-extension

cp -r \
  nnunet-tree-semantic-extension/nnUNet_results/Dataset3062_mindaomic_remap \
  "$nnUNet_results/"
```

The published model repo keeps the exact nnUNet results layout:

```text
nnunet-tree-semantic-extension/
├── README.md
└── nnUNet_results/
    └── Dataset3062_mindaomic_remap/
        └── nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring__nnUNetPlans__3d_fullres/
            ├── dataset.json
            ├── dataset_fingerprint.json
            ├── plans.json
            └── fold_0/
                ├── checkpoint_best.pth
                └── checkpoint_final.pth
```

## 6. Directory Structure

```
your_project/
├── nnUNet_raw/
│   └── Dataset3062_mindaomic_remap/
│       └── hierarchy.json          # Optional with modified trainer
│
├── nnUNet_results/
│   └── Dataset3062_mindaomic_remap/
│       └── nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring__nnUNetPlans__3d_fullres/
│           ├── dataset.json
│           ├── dataset_fingerprint.json
│           ├── plans.json
│           └── fold_0/
│               ├── checkpoint_best.pth
│               └── checkpoint_final.pth
│
└── your_input_images/
    ├── case001_0000.nii.gz
    └── case002_0000.nii.gz
```

**Note:** Input images must have `_0000` suffix (channel identifier).

## 7. Run Inference

```bash
nnUNetv2_predict \
  -i /path/to/your_input_images \
  -o /path/to/output \
  -d 3062 \
  -c 3d_fullres \
  -f 0 \
  -tr nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring
```

## 8. Cross-Dataset Evaluation

```bash
bash scripts/dgx/run_cross_dataset_evaluation.sh \
  <train_dataset_name> \
  <test_dataset_name> \
  <trainer> \
  <nnunet_root>
```

To check the installed trainer imports:

```bash
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerWassersteinLoss import nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring; print('Success!')"
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerGeneralizedWassersteinDiceLoss import nnUNetTrainerGeneralizedWassersteinDiceLossNoMirroring; print('Success!')"
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerGeneralizedWassersteinDiceLoss import nnUNetTrainerGeneralizedWassersteinDiceLoss_5LevelHierarchy_NoMirroring; print('Success!')"
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerHierarchicalCrossEntropyLoss import nnUNetTrainerHierarchicalCrossEntropyLossNoMirroring; print('Success!')"
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerHierarchicalCrossEntropyLoss import nnUNetTrainerHierarchicalCrossEntropyLoss_5LevelHierarchy_NoMirroring; print('Success!')"
```

The script expects `<nnunet_root>` to contain `nnUNet_raw/` and
`nnUNet_results/`. It writes predictions to:

```text
<nnunet_root>/nnUNet_raw/<test_dataset_name>/labelsTs_predicted_<train_dataset_id>/<trainer>/
```

and scores to:

```text
<nnunet_root>/nnUNet_results/<test_dataset_name>/<trainer>__nnUNetPlans__3d_fullres/score_<train_dataset_id>.txt
```

Use `--skip-predict` to score existing predictions without rerunning
`nnUNetv2_predict`:

```bash
bash scripts/dgx/run_cross_dataset_evaluation.sh --skip-predict \
  Dataset2154_mind_remap \
  Dataset3072_mindixi_remap \
  nnUNetTrainerBaselineLossNoMirroring \
  /nfs/home/jwang/nnunet
```

The script refuses to overwrite an existing score file unless `OVERWRITE=1` is
set.

## Cite this work

```bibtex
@misc{wang2025labeltree,
  title = {Label Tree Semantic Losses for Rich Multi-Class Medical Image Segmentation},
  author = {Wang, Junwen and MacCormac, Oscar and Rochford, William and Kujawa, Aaron and Shapey, Jonathan and Vercauteren, Tom},
  year = {2025},
  month = {nov},
  eprint = {2507.15777},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  doi = {10.48550/arXiv.2507.15777}
}

```
