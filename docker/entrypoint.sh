#!/usr/bin/env bash
# Starts vLLM on 127.0.0.1:8000, waits for the model to load, then serves the
# OpenJev API on :8080. If either process exits, the container exits too.
# Set OPENJEV_UPSTREAM to use an existing vLLM server instead.
# OPENJEV_BACKEND=clm (docker/Dockerfile.clm) serves Qwen3-8B as CLM's embedder instead of DiffusionGemma,
# and OPENJEV_BACKEND=jevk5 (docker/Dockerfile.jevk5) serves JevK5.
set -euo pipefail
# OPENJEV_BACKEND=diffusiongemma names DiffusionGemma; vllm, its 0.7 name, still works
[[ "${OPENJEV_BACKEND:-}" == diffusiongemma ]] && export OPENJEV_BACKEND=vllm
# d1-2b names d1-2B, whose backend is d1
[[ "${OPENJEV_BACKEND:-}" == d1-2b ]] && export OPENJEV_BACKEND=d1

# The gateway serves no model: it passes requests to the containers that do (openjev/gateway.py)
if [[ -n "${OPENJEV_UPSTREAM:-}" || "${OPENJEV_BACKEND:-}" == gateway ]]; then
  exec python -m openjev
fi
# Settings that follow from this container's GPU, for each one left empty, and a stop with a
# message if the model doesn't fit the memory free there (openjev/sizing.py)
if [[ "${OPENJEV_BACKEND:-vllm}" =~ ^(vllm|decider|d1|d1-3b)$ ]]; then
  sizing=$(python -m openjev.sizing) || exit 1
  eval "$sizing"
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
    --scheduling-policy "${OPENJEV_SCHEDULING_POLICY:-priority}" \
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
    --scheduling-policy "${OPENJEV_SCHEDULING_POLICY:-priority}" \
    ${OPENJEV_VLLM_ARGS:-} &
else
  MODEL="${OPENJEV_MODEL:-nvidia/diffusiongemma-26B-A4B-it-NVFP4}"
  export OPENJEV_TOKENIZER="${OPENJEV_TOKENIZER:-$MODEL}"
  # The checkpoint keeps its KV cache in FP8, which Triton attention reads only with native FP8
  # (compute capability 8.9 and up). On older GPUs, such as the RTX 3090, vLLM refuses to start
  # with it, so sizing (above) sets OPENJEV_KV_CACHE_DTYPE=bfloat16 there.
  KV_DTYPE="${OPENJEV_KV_CACHE_DTYPE:-}"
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
    --scheduling-policy "${OPENJEV_SCHEDULING_POLICY:-priority}" \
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
