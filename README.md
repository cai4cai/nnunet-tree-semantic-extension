# nnUNet Tree-Semantic Extension

Tree-semantic and hierarchy-aware training extensions for `nnUNet v2`, packaged as a lightweight add-on repository (without re-uploading the full `nnUNet` source).

## Repository structure

Current source layout:

```text
nnunet-tree-semantic-extension/
├── Dockerfile
├── README.md
├── hierarchy/
│   ├── __init__.py
│   ├── config.py
│   └── utils/
│       ├── __init__.py
│       └── utils.py
├── training/
│   ├── loss/
│   │   ├── treesemantic.py
│   │   └── treewasserstein.py
│   └── nnUNetTrainer/
│       ├── nnUNetTrainerTreeWeightedCE_plus_DiceLoss.py
│       └── nnUNetTrainerWassersteinLoss.py
└── tests/
    └── test_tree_losses.py
```

## What this extension provides

- Tree-weighted CE and CE+Dice losses
- Wasserstein-based hierarchy-aware loss
- Custom nnUNet trainer variants
- Utilities to parse `hierarchy.json` and build tree/edge representations

## Environment setup

### Option A: Native Python environment

Prerequisites:

- Python 3.10+
- `pip`
- A working `nnUNet v2` installation

Linux/WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install pytest
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install pytest
```

### Option B: Docker environment

Build image (from repo root):

```bash
docker build -t nnunet-tree-semantic:test .
```

Run tests in Docker:

- Windows CMD:

```cmd
docker run --rm -v "%cd%:/workspace" -w /workspace nnunet-tree-semantic:test python3 -m pytest -q
```

- Windows PowerShell:

```powershell
docker run --rm -v "${PWD}:/workspace" -w /workspace nnunet-tree-semantic:test python3 -m pytest -q
```

- Git Bash:

```bash
MSYS_NO_PATHCONV=1 docker run --rm -v "/c/Users/Junwen/PycharmProjects/nnunet-tree-semantic-extension:/workspace" -w /workspace nnunet-tree-semantic:test python3 -m pytest -q
```

Open an interactive shell:

```bash
docker run --rm -it -v "%cd%:/workspace" -w /workspace nnunet-tree-semantic:test bash
```

## Tests

Run locally:

```bash
python3 -m pytest -q
```

Current suite covers:

- `training/loss/treesemantic.py`
- `training/loss/treewasserstein.py`

## How to apply extension onto nnUNet

Because extension files import `nnunetv2.training.*`, copy these files into matching `nnUNet` package paths.

Assume:

- `NNUNET_REPO=/path/to/nnUNet`
- `EXT_REPO=/path/to/nnunet-tree-semantic-extension`

### 1) Copy trainer modules

```bash
cp "$EXT_REPO"/training/nnUNetTrainer/*.py \
  "$NNUNET_REPO"/nnunetv2/training/nnUNetTrainer/network_training/
```

### 2) Copy loss modules

```bash
cp "$EXT_REPO"/training/loss/*.py \
  "$NNUNET_REPO"/nnunetv2/training/loss/
```

### 3) Copy hierarchy modules

```bash
cp "$EXT_REPO"/hierarchy/config.py \
  "$NNUNET_REPO"/nnunetv2/training/hierarchy/
cp "$EXT_REPO"/hierarchy/utils/utils.py \
  "$NNUNET_REPO"/nnunetv2/training/hierarchy/utils/
cp "$EXT_REPO"/hierarchy/__init__.py \
  "$NNUNET_REPO"/nnunetv2/training/hierarchy/
cp "$EXT_REPO"/hierarchy/utils/__init__.py \
  "$NNUNET_REPO"/nnunetv2/training/hierarchy/utils/
```

## Example training command

```bash
nnUNetv2_train <DATASET_ID_OR_NAME> 3d_fullres all -tr nnUNetTrainerTreeWeightedCE_plus_DiceLoss
```

Alternative:

```bash
nnUNetv2_train <DATASET_ID_OR_NAME> 3d_fullres all -tr nnUNetTrainerWassersteinLoss
```

## Data requirement

Your dataset must include:

- `$nnUNet_raw/<DatasetName>/hierarchy.json`

## Publish this extension to GitHub

From `nnunet-tree-semantic-extension/`:

```bash
git init
git add .
git commit -m "Initial release: nnUNet tree semantic extension"
git branch -M main
git remote add origin https://github.com/<your-username>/nnunet-tree-semantic-extension.git
git push -u origin main
```

## Version compatibility

- Pin and document the upstream `nnUNet` commit/version used.
- Re-test after `nnUNet` updates because trainer/loss APIs may change.

## License and attribution

This extension builds on `nnUNet` (Apache-2.0). Keep upstream license headers in derived files and include attribution in this repository.
