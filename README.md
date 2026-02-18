# nnUNet Tree-Semantic Extension

## Build Docker image

From this repository root:

```bash
docker build -t nnunet-tree-semantic .
```

## Run container

### Bash

```bash
docker run --rm -it --gpus all --shm-size=16g \
  -v "xxx/nnunet-tree-semantic-extension":/workspace \
  -v "xxx/data":/data \
  -w /workspace \
  nnunet-tree-semantic bash
```

## Run with nnUNet

Use this extension with nnUNet (https://github.com/MIC-DKFZ/nnUNet) and run training the normal nnUNet way.

Example (in your container):

```bash
nnUNetv2_train 3062 3d_fullres 0 -tr nnUNetTrainerWassersteinLoss_5LevelHierarchy_NoMirroring
```

## Cite this work

```bibtex
@misc{
  title = {Label Tree Semantic Losses for Rich Multi-Class Medical Image Segmentation},
  author = {Wang, Junwen and MacCormac, Oscar and Rochford, William and Kujawa, Aaron and Shapey, Jonathan and Vercauteren, Tom},
  year = 2025,
  month = nov,
  primaryclass = {cs},
  doi = {10.48550/arXiv.2507.15777},
}

```
