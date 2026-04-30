FROM python:3.10-slim

ARG USER_ID=1000
ARG GROUP_ID=1000
ARG USER=nnunet
ARG NNUNET_VERSION=2.4.1
ARG TORCH_VERSION=2.3.0
ARG TORCHVISION_VERSION=0.18.0
ARG TORCHAUDIO_VERSION=2.3.0
ARG NUMPY_VERSION=1.26.4
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONUNBUFFERED=1

# Single base mount for nnUNet data (mount host nnunet_data here)
ENV NNUNET_DATA_ROOT=/data
ENV nnUNet_raw=${NNUNET_DATA_ROOT}/nnUNet_raw
ENV nnUNet_preprocessed=${NNUNET_DATA_ROOT}/nnUNet_preprocessed
ENV nnUNet_results=${NNUNET_DATA_ROOT}/nnUNet_results

WORKDIR /opt

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN addgroup --gid ${GROUP_ID} ${USER} && \
    adduser --disabled-password --gecos '' --uid ${USER_ID} --gid ${GROUP_ID} ${USER}

# Match the known-good nnU-Net stack used by aicregistry:5000/jwang:totalsegmentator.
# For CUDA wheels, pass: --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121
ARG TORCH_INDEX_URL=
RUN if [ -n "$TORCH_INDEX_URL" ]; then \
      pip install --no-cache-dir \
        torch=="${TORCH_VERSION}" \
        torchvision=="${TORCHVISION_VERSION}" \
        torchaudio=="${TORCHAUDIO_VERSION}" \
        --index-url "$TORCH_INDEX_URL"; \
    else \
      pip install --no-cache-dir \
        torch=="${TORCH_VERSION}" \
        torchvision=="${TORCHVISION_VERSION}" \
        torchaudio=="${TORCHAUDIO_VERSION}"; \
    fi
RUN pip install --no-cache-dir \
    numpy=="${NUMPY_VERSION}" \
    nnunetv2=="${NNUNET_VERSION}" \
    nibabel \
    scipy \
    surface-distance \
    pytest

# Bring extension files from this repo into the image
COPY hierarchy /tmp/extension/hierarchy
COPY training /tmp/extension/training

# Overlay extension files into the corresponding nnUNet package folders
RUN NNUNET_PACKAGE_DIR="$(python -c 'import pathlib, nnunetv2; print(pathlib.Path(nnunetv2.__file__).resolve().parent)')" && \
    mkdir -p "${NNUNET_PACKAGE_DIR}/training/hierarchy/utils" \
      "${NNUNET_PACKAGE_DIR}/training/loss" \
      "${NNUNET_PACKAGE_DIR}/training/nnUNetTrainer/network_training" && \
    cp /tmp/extension/hierarchy/config.py "${NNUNET_PACKAGE_DIR}/training/hierarchy/" && \
    cp /tmp/extension/hierarchy/__init__.py "${NNUNET_PACKAGE_DIR}/training/hierarchy/" && \
    cp /tmp/extension/hierarchy/utils/utils.py "${NNUNET_PACKAGE_DIR}/training/hierarchy/utils/" && \
    cp /tmp/extension/hierarchy/utils/__init__.py "${NNUNET_PACKAGE_DIR}/training/hierarchy/utils/" && \
    cp /tmp/extension/training/loss/*.py "${NNUNET_PACKAGE_DIR}/training/loss/" && \
    cp /tmp/extension/training/nnUNetTrainer/network_training/*.py "${NNUNET_PACKAGE_DIR}/training/nnUNetTrainer/network_training/"

RUN python -c "import importlib.metadata, numpy, torch; assert importlib.metadata.version('nnunetv2') == '${NNUNET_VERSION}'; assert numpy.__version__ == '${NUMPY_VERSION}'; assert torch.__version__.split('+')[0] == '${TORCH_VERSION}'"

WORKDIR /workspace
CMD ["bash"]
