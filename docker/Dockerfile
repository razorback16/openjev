# OpenJev's vLLM image: Perplexity's pplx-decider-v1.3 (openjev-1.0) and DiffusionGemma
# (openjev-0.1) on one vLLM. OPENJEV_BACKEND picks the model a container serves: decider (the
# default) or diffusiongemma. Three targets, the same layers with another default model:
#   docker build -f docker/Dockerfile.base -t razorback16/openjev-base:cu130-torch2.14 .
#   docker build -f docker/Dockerfile -t razorback16/openjev:1.0.0 .
#   docker build -f docker/Dockerfile --target decider -t razorback16/openjev-decider:1.0.0 .
#   docker build -f docker/Dockerfile --target diffusiongemma -t razorback16/openjev-diffusiongemma:1.0.0 .
# docker-compose.yml runs it with d1 (docker/Dockerfile.d1). The other 0.7 models keep their
# own images (docker/Dockerfile.laya, .verdict, .clm, .jevk5, .clef).
#
# vLLM is the latest release, from its published wheel; it runs on Ampere and newer. Decider
# runs vLLM inside the API server (openjev/decider_plugin.py); DiffusionGemma runs `vllm serve`
# beside it (docker/entrypoint.sh).
ARG BASE_IMAGE=razorback16/openjev-base:cu130-torch2.14
FROM ${BASE_IMAGE} AS runtime

ARG VLLM_VERSION=0.34.0

# FlashInfer and vLLM's Triton kernels compile some kernels on first start
RUN apt-get update && apt-get install -y --no-install-recommends \
        cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 cuda-nvrtc-dev-13-0 \
        cuda-cuobjdump-13-0 libcurand-dev-13-0 libcublas-dev-13-0 libnuma-dev \
    && rm -rf /var/lib/apt/lists/*
ENV CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH

RUN uv pip install --python /opt/venv/bin/python --no-cache "vllm==${VLLM_VERSION}" torch==2.14.0

# DiffusionGemma's two edits to vLLM; each fails the build if its anchor moved.
# - A choice may have 255 options, and one read asks for every option's exact logprob.
#   Upstream's cap of 128 ids per request is the only thing in the way; it also sizes a
#   per-request buffer in the logprob kernel (512 ids is 2 KiB a request).
# - Image tokens attend bidirectionally inside their own span, as the checkpoint was trained
#   to expect (docker/patches/vision_prefix_lm.py).
COPY docker/patches/vision_prefix_lm.py /tmp/
RUN V=$(python -c "import importlib.util as u; print(u.find_spec('vllm').submodule_search_locations[0])") \
    && grep -q '^MAX_LOGPROB_TOKEN_IDS = 128$' "$V/sampling_params.py" \
    && sed -i 's/^MAX_LOGPROB_TOKEN_IDS = 128$/MAX_LOGPROB_TOKEN_IDS = 512/' "$V/sampling_params.py" \
    && python /tmp/vision_prefix_lm.py "$V/model_executor/models/diffusion_gemma.py" \
    && rm /tmp/vision_prefix_lm.py

# The API server goes last so a code change only rebuilds a few small layers.
WORKDIR /app
COPY pyproject.toml README.md ./
COPY openjev ./openjev
RUN uv pip install --python /opt/venv/bin/python --no-cache .
COPY docker/entrypoint.sh /usr/local/bin/openjev-entrypoint

ENV OPENJEV_HOST=0.0.0.0 OPENJEV_PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=1200s \
    CMD curl -sf http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["openjev-entrypoint"]

# razorback16/openjev-diffusiongemma: DiffusionGemma by default
FROM runtime AS diffusiongemma
ENV OPENJEV_BACKEND=diffusiongemma

# razorback16/openjev-decider: pplx-decider-v1.3 by default
FROM runtime AS decider
ENV OPENJEV_BACKEND=decider

# razorback16/openjev (the default target): pplx-decider-v1.3 by default, DiffusionGemma with
# OPENJEV_BACKEND=diffusiongemma
FROM runtime AS openjev
ENV OPENJEV_BACKEND=decider
