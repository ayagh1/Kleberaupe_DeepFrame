# ============================================================
# Kleberaupe_DeepFrame — glue-bead segmentation training, Docker image
# Matches the working local environment: torch 2.6.0+cu124 (verified on
# the RTX 4060 laptop GPU). Uses a matching official PyTorch CUDA 12.4 image.
# ============================================================

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

# ---- System dependencies ----
# libgl1 / libglib2.0-0 are required by opencv-python (used by albumentations)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# ---- Python dependencies ----
# requirements-docker.txt has no torch/torchvision pin (confirmed) so this
# will not disturb the CUDA-matched torch already in the base image.
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-docker.txt

ENV PYTHONUNBUFFERED=1

# No CMD / no COPY of project code here on purpose — the entire
# Kleberaupe_DeepFrame folder (code, data, splits, output) is bind-mounted
# at runtime via docker-compose.yml, so the container always runs whatever
# is currently on disk. Commands are passed per-run via `docker compose run`.