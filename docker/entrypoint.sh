#!/usr/bin/env bash
# Starts vLLM on 127.0.0.1:8000, waits for the model to load, then serves the
# OpenJev API on :8080. If either process exits, the container exits too.
# Set OPENJEV_UPSTREAM to use an existing vLLM server instead.
# OPENJEV_BACKEND=clm (docker/Dockerfile.clm) serves Qwen3-8B as CLM's embedder instead of DiffusionGemma,
# and OPENJEV_BACKEND=jevk5 (docker/Dockerfile.jevk5) serves JevK5.
set -euo pipefail
# A one-GPU preset (docker/hardware/rtx3090, rtx4090) holds one model, so compose's two paired
# services would not both fit: they stop here, and the solo service runs the model instead.
if [[ "${OPENJEV_ONE_MODEL:-}" == 1 && "${OPENJEV_PAIRED:-}" == 1 ]]; then
  echo "openjev: one model fits this GPU, so this preset runs it alone: docker compose down, then" >&2
  echo "openjev:   OPENJEV_HARDWARE=<the same> docker compose up -d solo" >&2
  echo "openjev: for pplx-decider-v1.3, or with OPENJEV_SOLO=diffusiongemma-26b for DiffusionGemma." >&2
  exit 1
fi
# OPENJEV_BACKEND=diffusiongemma names DiffusionGemma; vllm, its 0.7 name, still works
[[ "${OPENJEV_BACKEND:-}" == diffusiongemma ]] && export OPENJEV_BACKEND=vllm
# d1-2b names d1-2B, whose backend is d1
[[ "${OPENJEV_BACKEND:-}" == d1-2b ]] && export OPENJEV_BACKEND=d1

if [[ -n "${OPENJEV_UPSTREAM:-}" ]]; then
  exec python -m openjev
fi
# Clef and pplx-decider-v1.3 (decider) run vLLM inside the API server, not as a second process, and
# d1-2B and d1-3B (d1, d1-3b) run on transformers inside it (openjev/d1.py)
if [[ "${OPENJEV_BACKEND:-vllm}" =~ ^(clef|clef-flash|decider|d1|d1-3b)$ ]]; then
  exec python -m openjev
fi


if [[ "${OPENJEV_BACKEND:-vllm}" == clm ]]; then
  # CLM's heads were trained on Qwen3-8B's last-token embeddings, as vLLM's pooling runner
  # makes them. States are short (2,048 tokens), so the whole state fits in one prefill;
  # prefix caching reuses a state shared by several questions.
  MODEL="${OPENJEV_MODEL:-Qwen/Qwen3-8B-FP8}"
  vllm serve "$MODEL" \
    --served-model-name "${OPENJEV_UPSTREAM_MODEL:-qwen3-8b}" \
    --host 127.0.0.1 --port 8000 \
    --runner pooling --pooler-config '{"pooling_type": "LAST"}' \
    --enable-prefix-caching \
    --max-num-seqs "${OPENJEV_MAX_NUM_SEQS:-64}" \
    --max-model-len "${OPENJEV_MAX_MODEL_LEN:-2048}" \
    --gpu-memory-utilization "${OPENJEV_GPU_UTIL:-0.85}" \
    ${OPENJEV_VLLM_ARGS:-} &
elif [[ "${OPENJEV_BACKEND:-vllm}" == jevk5 ]]; then
  # One prefill per read and one token out: the letters' logprobs at the answer position.
  # The evidence opens the prompt, so questions about one state share a cached prefix.
  MODEL="${OPENJEV_MODEL:-alibiserikbay/JevK5}"
  vllm serve "$MODEL" \
    --served-model-name "${OPENJEV_UPSTREAM_MODEL:-jevk5}" \
    --host 127.0.0.1 --port 8000 \
    --enable-prefix-caching \
    --max-num-seqs "${OPENJEV_MAX_NUM_SEQS:-64}" \
    --max-model-len "${OPENJEV_MAX_MODEL_LEN:-16384}" \
    --gpu-memory-utilization "${OPENJEV_GPU_UTIL:-0.85}" \
    ${OPENJEV_VLLM_ARGS:-} &
else
  MODEL="${OPENJEV_MODEL:-nvidia/diffusiongemma-26B-A4B-it-NVFP4}"
  export OPENJEV_TOKENIZER="${OPENJEV_TOKENIZER:-$MODEL}"
  # The checkpoint keeps its KV cache in FP8, which Triton attention reads only with native FP8
  # (compute capability 8.9 and up: Ada, Hopper, Blackwell). On older GPUs, such as the RTX 3090,
  # vLLM refuses to start with it, so the KV cache is bf16 there. OPENJEV_KV_CACHE_DTYPE sets it.
  KV_DTYPE="${OPENJEV_KV_CACHE_DTYPE:-}"
  if [[ -z "$KV_DTYPE" ]] && python -c 'import sys, torch
n = torch.cuda.device_count()
sys.exit(0 if n and min(torch.cuda.get_device_capability(i) for i in range(n)) < (8, 9) else 1)' 2>/dev/null; then
    KV_DTYPE=bfloat16
    echo "openjev: this GPU has no native FP8, so the KV cache is bf16"
  fi
  export OPENJEV_CANVAS="${OPENJEV_CANVAS:-64}"

  vllm serve "$MODEL" \
    --served-model-name dgemma \
    --host 127.0.0.1 --port 8000 \
    --diffusion-config "{\"canvas_length\": ${OPENJEV_CANVAS}}" \
    --max-logprobs 32 \
    --limit-mm-per-prompt "{\"image\": ${OPENJEV_MAX_IMAGES:-8}, \"video\": 0}" \
    --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --override-generation-config '{"max_new_tokens": null}' \
    --enable-prefix-caching \
    --async-scheduling \
    --attention-backend TRITON_ATTN \
    --max-num-seqs "${OPENJEV_MAX_NUM_SEQS:-64}" \
    --max-model-len "${OPENJEV_MAX_MODEL_LEN:-65536}" \
    --gpu-memory-utilization "${OPENJEV_GPU_UTIL:-0.9}" \
    ${KV_DTYPE:+--kv-cache-dtype "$KV_DTYPE"} \
    ${OPENJEV_VLLM_ARGS:-} &
fi
vllm_pid=$!
trap 'kill -TERM $(jobs -p) 2>/dev/null; wait' TERM INT

echo "openjev: waiting for vLLM to load $MODEL"
until curl -sf http://127.0.0.1:8000/health >/dev/null; do
  kill -0 "$vllm_pid" 2>/dev/null || { echo "openjev: vLLM exited during startup" >&2; exit 1; }
  sleep 5
done

# DiffusionGemma's warmup; the other backends warm themselves up before /health answers
[[ "${OPENJEV_BACKEND:-vllm}" != vllm ]] || python -m openjev.warmup
python -m openjev &
wait -n
echo "openjev: a process exited; stopping" >&2
kill -TERM $(jobs -p) 2>/dev/null || true
wait
exit 1
