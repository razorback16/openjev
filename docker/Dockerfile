# OpenJev 1.0 (openjev-1.0): Perplexity's pplx-decider-v1.3 on vLLM inside the API server, as
# vLLM's own D3ForSequenceClassification (see openjev/decider_plugin.py). Build the torch 2.14
# base first:
#   docker build -f docker/Dockerfile.base --build-arg TORCH_VERSION=2.14.0 \
#       -t razorback16/openjev-base:cu130-torch2.14 .
#   docker build -f docker/Dockerfile -t razorback16/openjev:1.0.0 .
# docker-compose.yml runs it with d1 (docker/Dockerfile.d1). OpenJev 0.7's models keep their own
# images (razorback16/openjev:0.7.0 is DiffusionGemma, docker/Dockerfile.diffusiongemma).
#
# vLLM is the latest release, from its published wheel. It runs on Ampere and newer.
# OPENJEV_DECIDER_MODEL picks a quantization; OPENJEV_TENSOR_PARALLEL=2 splits one over two GPUs.
ARG BASE_IMAGE=razorback16/openjev-base:cu130-torch2.14
FROM ${BASE_IMAGE}

ARG VLLM_VERSION=0.34.0

# FlashInfer and vLLM's Triton kernels compile some kernels on first start
RUN apt-get update && apt-get install -y --no-install-recommends \
        cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 cuda-nvrtc-dev-13-0 \
        cuda-cuobjdump-13-0 libcurand-dev-13-0 libcublas-dev-13-0 libnuma-dev \
    && rm -rf /var/lib/apt/lists/*
ENV CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH

RUN uv pip install --python /opt/venv/bin/python --no-cache "vllm==${VLLM_VERSION}" torch==2.14.0

# The API server goes last so a code change only rebuilds a few small layers.
WORKDIR /app
COPY pyproject.toml README.md ./
COPY openjev ./openjev
RUN uv pip install --python /opt/venv/bin/python --no-cache .
COPY docker/entrypoint.sh /usr/local/bin/openjev-entrypoint

ENV OPENJEV_BACKEND=decider OPENJEV_HOST=0.0.0.0 OPENJEV_PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=1200s \
    CMD curl -sf http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["openjev-entrypoint"]
