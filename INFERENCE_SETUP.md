# Running Inference Without Docker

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

## 5. Directory Structure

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
│           ├── plans.json
│           └── fold_0/
│               └── checkpoint_best.pth
│
└── your_input_images/
    ├── case001_0000.nii.gz
    └── case002_0000.nii.gz
```

**Note:** Input images must have `_0000` suffix (channel identifier).

## 6. Run Inference

```bash
nnUNetv2_predict \
  -i /path/to/your_input_images \
  -o /path/to/output \
  -d 3062 \
  -c 3d_fullres \
  -f 0 \
  -tr nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring
```

## 7. Verify Installation

```bash
python -c "from nnunetv2.training.nnUNetTrainer.network_training.nnUNetTrainerWassersteinLoss import nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring; print('Success!')"
```

## Note on hierarchy.json

The original trainer requires `hierarchy.json` in `nnUNet_raw/Dataset3062_mindaomic_remap/`.

The modified trainer (`nnUNetTrainerWassersteinLoss.py` in this repo) allows inference without this file by falling back to base loss when the file is missing.
