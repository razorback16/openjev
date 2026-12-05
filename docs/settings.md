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
| `OPENJEV_MODEL_ROUTES` | unset | `name=url,...`: other OpenJev servers. A request for one of these model names goes to that server unchanged. The gateway adds these to the models it finds |
| `OPENJEV_FORWARD_TIMEOUT` | `300` | seconds before a request forwarded to another OpenJev server is a 503 |
| `OPENJEV_UPSTREAM` | unset | external vLLM server URL. When set, the container does not start its own |
| `OPENJEV_MODEL` | `nvidia/diffusiongemma-26B-A4B-it-NVFP4` | weights for the built-in vLLM. `Qwen/Qwen3-8B-FP8` for `clm`, `alibiserikbay/JevK5` for `jevk5` |
| `OPENJEV_GPU_UTIL` | `0.9` | vLLM `--gpu-memory-utilization`. `0.85` for `clm` and `jevk5` |
| `OPENJEV_MAX_NUM_SEQS` | `64` | vLLM `--max-num-seqs` |
| `OPENJEV_MAX_MODEL_LEN` | `65536` | vLLM `--max-model-len`. `2048` for `clm`, `16384` for `jevk5` |
| `OPENJEV_KV_CACHE_DTYPE` | the checkpoint's | DiffusionGemma's KV cache, vLLM `--kv-cache-dtype`. Unset keeps the checkpoint's FP8 on GPUs with native FP8 (compute capability 8.9 and up); on older ones, which refuse FP8, the container sets `bfloat16` ([Hosting](#hosting)) |
| `OPENJEV_PROMPT_LOGPROB_CHUNK` | `1024` | DiffusionGemma: how many tokens' logits vLLM computes at once for prompt logprobs. `256` lets it fit one 24 GB GPU (with `OPENJEV_MAX_MODEL_LEN=32768` and `OPENJEV_GPU_UTIL=0.93`); the logprobs are the same |
| `OPENJEV_VLLM_ARGS` | unset | extra `vllm serve` flags |
| `OPENJEV_CANVAS` | `64` | canvas length. Also sets the built-in vLLM's `--diffusion-config` |
| `OPENJEV_CONSTRAINED` | `0` | `1` sends vLLM's `diffusion_constrained`: a read scores only its label tokens, which is faster. Probabilities are normalized over the labels, so the uncertainty that triggers re-reads is measured differently |
| `OPENJEV_MAX_INFLIGHT` | `64` | reads in flight to vLLM |
| `OPENJEV_MAX_QUEUE` | `512` | decisions in progress, running or waiting; past it a lighter request takes the heaviest one's place, and the heavier gets a 529 ([priority](api.md#priority)) |
| `OPENJEV_SCHEDULING_POLICY` | `priority` | how vLLM orders waiting requests: `priority` (the request's `priority` field) or `fcfs`. `fcfs` when `OPENJEV_UPSTREAM` is set, since a vLLM of your own schedules first come first served unless started otherwise |
| `OPENJEV_MAX_QUESTIONS` | `256` | questions per request, before a 400 |
| `OPENJEV_MAX_BODY_BYTES` | `67108864` | request body size limit, before a 413 |
| `OPENJEV_API_KEY` | unset | require `Authorization: Bearer <key>` |
| `OPENJEV_ORIGIN_SECRET` | unset | require an `X-Origin-Secret` header (for use behind a proxy) |
| `OPENJEV_MAX_IMAGES` | `8` | images per request. Also sets the built-in vLLM's `--limit-mm-per-prompt` |
| `OPENJEV_MAX_IMAGE_BYTES` | `5242880` | size limit per image, after base64 decoding |
| `OPENJEV_GEN_MAX_INFLIGHT` | `8` | text generations that run at once |
| `OPENJEV_GEN_MAX_QUEUE` | `32` | waiting generations; past it a lighter request takes the place of the heaviest one waiting, and the heavier gets a 529 |
| `OPENJEV_GEN_MAX_TOKENS` | `8192` | cap on `max_tokens` for text generation |
| `OPENJEV_WARMUP` | `1` | `0` skips the warm-up requests before the API opens. The warm-up saves the first users several seconds of compilation, and sets d1's memory limit. |

## Hosting

[docker-compose.yml](../docker-compose.yml) runs each model in its own container behind a gateway.
These are read by compose, from `.env` or the shell:

| Variable | Default | Meaning |
|---|---|---|
| `COMPOSE_PROFILES` | none | the models to run, comma-separated: `decider`, `diffusiongemma`, `d1`, `laya`, `verdict`, `clm`, `jevk5`, `clef`. Compose's own setting; `--profile` on the command line works too |
| `DECIDER_GPU`, `DIFFUSIONGEMMA_GPU`, `D1_GPU`, `LAYA_GPU`, ... | `0` | each model's GPU, as `nvidia-smi` numbers them. `D1_GPU=0,1` splits d1-2B over two |
| `OPENJEV_DEFAULT_MODEL` | pplx-decider-v1.3, else diffusiongemma-26b, else the first found | the model `openjev-latest`, `jev-latest` and `jev-preview` name |
| `OPENJEV_BIND` | `127.0.0.1` | the address the gateway's port 8080 is published on |
| `OPENJEV_MODELS_DIR` | `./models` | local checkpoints, mounted at `/models` (the FP8 decider) |
| `OPENJEV_DECIDER_MODE` | `isolated` | pplx-decider-v1.3's question layout ([settings](pplx-decider.md#settings)) |
| `OPENJEV_D1` | `d1-2b` | the d1 the `d1` profile runs: `d1-2b` or `d1-3b` |
| `OPENJEV_API_KEY`, `OPENJEV_ORIGIN_SECRET` | unset | passed to every container; the gateway checks them and forwards them |

**The gateway** (`OPENJEV_BACKEND=gateway`, `razorback16/openjev-gateway`) serves no model and needs
no GPU. Every `OPENJEV_GATEWAY_REFRESH` seconds (default 5) it asks each container in
`OPENJEV_GATEWAY_BACKENDS` (every model service in the compose file) for its `/health` and
`/v1/models`, and passes each request to the container serving its model. Old names
(`openjev-1.0`, `openjev-0.1`) reach their model. `/v1/models` lists the models whose containers are
up; a request for a model whose container went down gets a 503 to retry, and one for a model no
container serves gets a 400 that names the models that run. `/health?routes=1` adds each model's
own health.

**Settings from the GPU.** Before pplx-decider-v1.3, DiffusionGemma or d1 starts, its container
looks at its GPU and sets each of these that is unset ([openjev/sizing.py](../openjev/sizing.py)):

| GPU | `pplx-decider-v1.3` | `diffusiongemma-26b` |
|---|---|---|
| under 64 GiB (RTX 3090, 4090) | `OPENJEV_DECIDER_MODEL=razorback16/pplx-decider-v1.3-W4A16-GPTQ`, `OPENJEV_GPU_UTIL=0.96`, `OPENJEV_KV_CACHE_BYTES=800000000`, `OPENJEV_MAX_NUM_SEQS=8` | `OPENJEV_MAX_MODEL_LEN=32768`, `OPENJEV_GPU_UTIL=0.93`, `OPENJEV_PROMPT_LOGPROB_CHUNK=256`, `OPENJEV_MAX_NUM_SEQS=32` |
| 64 GiB and up (RTX PRO 6000) | `OPENJEV_DECIDER_MODEL=/models/pplx-decider-v1.3-FP8`, 47.8 GiB (`OPENJEV_GPU_UTIL=0.50` on 96 GB), `OPENJEV_MAX_NUM_SEQS=16` | `OPENJEV_MAX_MODEL_LEN=65536`, 33.5 GiB (`OPENJEV_GPU_UTIL=0.35` on 96 GB), `OPENJEV_MAX_NUM_SEQS=32` |

Both also get `OPENJEV_TENSOR_PARALLEL=1` and `OPENJEV_DECIDER_MAX_TOKENS=32768` (the decider), and
`OPENJEV_KV_CACHE_DTYPE=bfloat16` below compute capability 8.9 (DiffusionGemma). d1-2B given
several GPUs gets `OPENJEV_DEVICE` over all of them. A model split with tensor parallelism
(`OPENJEV_TENSOR_PARALLEL`, or `--tensor-parallel-size` in `OPENJEV_VLLM_ARGS`) keeps its own
settings. Then the container checks that the model fits the memory free on its GPU, and if it
doesn't, stops with a message that names the GPU and what to change. `OPENJEV_SIZING=0` skips all
of it.

To change a setting for one model, use `docker-compose.override.yml`, which compose reads beside
`docker-compose.yml`:

```yaml
services:
  diffusiongemma:
    environment:
      OPENJEV_MAX_NUM_SEQS: "16"
```
