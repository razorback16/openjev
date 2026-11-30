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

if [[ -n "${OPENJEV_UPSTREAM:-}" ]]; then
  exec python -m openjev
fi
# Clef and OpenJev 1.0 (decider) run vLLM inside the API server, not as a second process
if [[ "${OPENJEV_BACKEND:-vllm}" =~ ^(clef|clef-flash|decider)$ ]]; then
  exec python -m openjev
fi

if [[ "${OPENJEV_BACKEND:-vllm}" =~ ^(d1|d1-3b)$ ]]; then
  # d1-2B (d1) or d1-3B (d1-3b) on llama.cpp's llama-server, which answers /v1/systemone itself.
  # A request is read in one micro-batch (its attention is not causal), so OPENJEV_D1_BATCH is the
  # longest request in tokens (8192: a picture's full 4,096 tokens and a long state; d1-3B reads
  # up to 32768); it also sizes the compute buffer, about 1.2 GB at 8192 for d1-2B.
  # OPENJEV_D1_SLOTS requests run side by side.
  # OPENJEV_D1_SPLIT=tensor splits d1 over all the container's GPUs (llama.cpp's tensor mode),
  # as beside OpenJev 1.0 on the desktop's two 3090s; OPENJEV_D1_TENSOR_SPLIT weights it.
  if [[ "$OPENJEV_BACKEND" == d1-3b ]]; then
    NAME=d1-3B ALIAS=d1-3b DEFAULT_REV=bb1e436ea78eb96a3f1acb6da865f70c2fbeb563
  else
    NAME=d1-2B ALIAS=d1-2b DEFAULT_REV=4a181094d1b6addfaa3a0956f78e7ab2aa406a0c
  fi
  REPO="${OPENJEV_D1_REPO:-LiquidAI/$NAME-GGUF}" QUANT="${OPENJEV_D1_QUANT:-Q8_0}"
  REV="${OPENJEV_D1_REVISION:-$DEFAULT_REV}"
  read -r MODEL MMPROJ < <(python - "$REPO" "$NAME" "$QUANT" "$REV" <<'PY'
import sys
from huggingface_hub import hf_hub_download
repo, name, quant, rev = sys.argv[1:]
print(hf_hub_download(repo, f"{name}-{quant}.gguf", revision=rev),
      hf_hub_download(repo, f"mmproj-{name}-Q8_0.gguf", revision=rev))
PY
)
  SLOTS="${OPENJEV_D1_SLOTS:-8}" BATCH="${OPENJEV_D1_BATCH:-8192}"
  SPLIT=(--split-mode "${OPENJEV_D1_SPLIT:-none}")
  [[ -n "${OPENJEV_D1_TENSOR_SPLIT:-}" ]] && SPLIT+=(--tensor-split "$OPENJEV_D1_TENSOR_SPLIT")
  /app/llama-server -m "$MODEL" --mmproj "$MMPROJ" --alias "$ALIAS" --host 127.0.0.1 --port 8000 \
    -ngl 999 -b "$BATCH" -ub "$BATCH" -np "$SLOTS" -c $((SLOTS * BATCH)) "${SPLIT[@]}" \
    -fa on -ctk q8_0 -ctv q8_0 ${OPENJEV_LLAMA_ARGS:-} &
  LLAMA=$!
  until curl -sf http://127.0.0.1:8000/health >/dev/null; do
    kill -0 "$LLAMA" 2>/dev/null || { echo "llama-server exited" >&2; exit 1; }
    sleep 2
  done
  export OPENJEV_UPSTREAM=http://127.0.0.1:8000
  python -m openjev &
  wait -n
  exit 1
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
