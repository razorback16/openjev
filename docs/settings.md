# Settings

The server reads its settings from the environment. The settings for one backend only are in
that backend's section: [pplx-decider-v1.3](pplx-decider.md#settings), [d1](d1.md),
[DiffusionGemma on Apple silicon](diffusiongemma.md#apple-silicon),
[Laya and Verdict](other-models.md#laya-and-verdict), [CLM](other-models.md#clm),
[JevK5](other-models.md#jevk5) and [Clef](other-models.md#clef).

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_BACKEND` | `vllm` (each image sets its own) | `decider` for [pplx-decider-v1.3](pplx-decider.md), `d1` (or `d1-2b`) for d1-2B, `d1-3b` for d1-3B; `diffusiongemma` (or `vllm`) for DiffusionGemma on vLLM, `mlx` to run it in-process on Apple silicon. `laya` or `verdict` for a [small encoder model](other-models.md#laya-and-verdict), `clm` for [CLM](other-models.md#clm), `jevk5` for [JevK5](other-models.md#jevk5), `clef` or `clef-flash` for [Clef](other-models.md#clef) |
| `OPENJEV_DEVICE` | unset | where an in-process model runs: `cuda`, `cpu`, or GPUs such as `cuda:1` (two, such as `cuda:0,cuda:1`, split d1-2B). Unset uses CUDA when a GPU is present. `pplx-decider-v1.3` ignores it |
| `OPENJEV_HARDWARE` | none (compose) | `docker-compose.yml` only: the folder in `docker/hardware` whose settings files (one per model, `<model>.env`) the containers use: `rtx3090x2`, `rtx4090x2`, `rtxpro6000`, or one 24 GB GPU, `rtx3090` or `rtx4090` |
| `OPENJEV_SOLO` | `pplx-decider-v1.3` | `docker-compose.yml` only: the model the `solo` service runs alone, `pplx-decider-v1.3` or `diffusiongemma-26b`. The way to run `rtx3090` and `rtx4090` |
| `OPENJEV_MODEL_ROUTES` | unset | `name=url,...`: other OpenJev servers. A request for one of these model names goes to that server unchanged. |
| `OPENJEV_FORWARD_TIMEOUT` | `300` | seconds before a request forwarded to another OpenJev server is a 503 |
| `OPENJEV_UPSTREAM` | unset | external vLLM server URL. When set, the container does not start its own |
| `OPENJEV_MODEL` | `nvidia/diffusiongemma-26B-A4B-it-NVFP4` | weights for the built-in vLLM. `Qwen/Qwen3-8B-FP8` for `clm`, `alibiserikbay/JevK5` for `jevk5` |
| `OPENJEV_GPU_UTIL` | `0.9` | vLLM `--gpu-memory-utilization`. `0.85` for `clm` and `jevk5` |
| `OPENJEV_MAX_NUM_SEQS` | `64` | vLLM `--max-num-seqs` |
| `OPENJEV_MAX_MODEL_LEN` | `65536` | vLLM `--max-model-len`. `2048` for `clm`, `16384` for `jevk5` |
| `OPENJEV_KV_CACHE_DTYPE` | the checkpoint's | DiffusionGemma's KV cache, vLLM `--kv-cache-dtype`. Unset keeps the checkpoint's FP8 on GPUs with native FP8 (compute capability 8.9 and up) and uses `bfloat16` on older ones, which refuse FP8 |
| `OPENJEV_PROMPT_LOGPROB_CHUNK` | `1024` | DiffusionGemma: how many tokens' logits vLLM computes at once for prompt logprobs. `256` lets it fit one 24 GB GPU (with `OPENJEV_MAX_MODEL_LEN=32768` and `OPENJEV_GPU_UTIL=0.93`); the logprobs are the same |
| `OPENJEV_VLLM_ARGS` | unset | extra `vllm serve` flags |
| `OPENJEV_CANVAS` | `64` | canvas length. Also sets the built-in vLLM's `--diffusion-config` |
| `OPENJEV_CONSTRAINED` | `0` | `1` sends vLLM's `diffusion_constrained`: a read scores only its label tokens, which is faster. Probabilities are normalized over the labels, so the uncertainty that triggers re-reads is measured differently |
| `OPENJEV_MAX_INFLIGHT` | `64` | reads in flight to vLLM |
| `OPENJEV_MAX_QUEUE` | `512` | waiting decisions before the server returns 529 |
| `OPENJEV_MAX_QUESTIONS` | `256` | questions per request, before a 400 |
| `OPENJEV_MAX_BODY_BYTES` | `67108864` | request body size limit, before a 413 |
| `OPENJEV_API_KEY` | unset | require `Authorization: Bearer <key>` |
| `OPENJEV_ORIGIN_SECRET` | unset | require an `X-Origin-Secret` header (for use behind a proxy) |
| `OPENJEV_MAX_IMAGES` | `8` | images per request. Also sets the built-in vLLM's `--limit-mm-per-prompt` |
| `OPENJEV_MAX_IMAGE_BYTES` | `5242880` | size limit per image, after base64 decoding |
| `OPENJEV_GEN_MAX_INFLIGHT` | `8` | text generations that run at once |
| `OPENJEV_GEN_MAX_QUEUE` | `32` | waiting generations before the server returns 529 |
| `OPENJEV_GEN_MAX_TOKENS` | `8192` | cap on `max_tokens` for text generation |
| `OPENJEV_WARMUP` | `1` | `0` skips the warm-up requests before the API opens. The warm-up saves the first users several seconds of compilation, and sets d1's memory limit. |
