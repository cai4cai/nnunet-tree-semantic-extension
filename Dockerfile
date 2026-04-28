FROM python:3.10-slim

# Use latest nnUNet from upstream
ARG NNUNET_REPO_URL=https://github.com/MIC-DKFZ/nnUNet.git
ARG USER_ID=1000
ARG GROUP_ID=1000
ARG USER=nnunet
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONUNBUFFERED=1
ENV NNUNET_SRC=/opt/nnUNet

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

# Install latest PyTorch stack.
# For CUDA wheels, pass: --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
ARG TORCH_INDEX_URL=
RUN if [ -n "$TORCH_INDEX_URL" ]; then \
      pip install --no-cache-dir torch torchvision torchaudio --index-url "$TORCH_INDEX_URL"; \
    else \
      pip install --no-cache-dir torch torchvision torchaudio; \
    fi
RUN pip install --no-cache-dir pytest

# Clone latest nnUNet and install
RUN git clone --depth 1 ${NNUNET_REPO_URL} ${NNUNET_SRC}
RUN pip install --no-cache-dir -e ${NNUNET_SRC}

# Bring extension files from this repo into the image
COPY hierarchy /tmp/extension/hierarchy
COPY training /tmp/extension/training

# Overlay extension files into the corresponding nnUNet package folders
RUN mkdir -p ${NNUNET_SRC}/nnunetv2/training/hierarchy/utils \
    ${NNUNET_SRC}/nnunetv2/training/loss \
    ${NNUNET_SRC}/nnunetv2/training/nnUNetTrainer/network_training

RUN cp /tmp/extension/hierarchy/config.py ${NNUNET_SRC}/nnunetv2/training/hierarchy/ && \
    cp /tmp/extension/hierarchy/__init__.py ${NNUNET_SRC}/nnunetv2/training/hierarchy/ && \
    cp /tmp/extension/hierarchy/utils/utils.py ${NNUNET_SRC}/nnunetv2/training/hierarchy/utils/ && \
    cp /tmp/extension/hierarchy/utils/__init__.py ${NNUNET_SRC}/nnunetv2/training/hierarchy/utils/ && \
    cp /tmp/extension/training/loss/*.py ${NNUNET_SRC}/nnunetv2/training/loss/ && \
    cp /tmp/extension/training/nnUNetTrainer/network_training/*.py ${NNUNET_SRC}/nnunetv2/training/nnUNetTrainer/network_training/

# Reinstall so entry points/imports are refreshed with overlaid files
RUN pip install --no-cache-dir -e ${NNUNET_SRC}
RUN pip install --no-cache-dir nibabel scipy

WORKDIR /workspace
CMD ["bash"]
