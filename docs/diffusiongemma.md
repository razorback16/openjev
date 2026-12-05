# DiffusionGemma (`diffusiongemma-26b`)

[DiffusionGemma 26B-A4B](https://huggingface.co/google/diffusiongemma-26B-A4B-it) (by Google,
Apache-2.0; 26B parameters with 4B active) is one of OpenJev 1.0's two top models, beside
[pplx-decider-v1.3](pplx-decider.md). OpenJev runs it from NVFP4 weights:
[huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4). It reads text and images, up to 65,536 tokens (32,768 on one
24 GB GPU), and it is the one OpenJev model that also writes text: `diffusiongemma-26b` on
`/v1/chat/completions`. The settings every backend shares are in [settings.md](settings.md).

It runs from OpenJev 1.0's vLLM image, `razorback16/openjev:1.0.1` with
`OPENJEV_BACKEND=diffusiongemma`, also tagged `razorback16/openjev-diffusiongemma:1.0.1`. In OpenJev's
compose it is the `diffusiongemma` profile, on the GPU `DIFFUSIONGEMMA_GPU` names, and the gateway's
`:8080` serves it beside the other models ([Run it](../README.md#run-it)). It takes its settings
from that GPU when it starts: on a 24 GB GPU 32,768 tokens and the whole GPU, on 64 GiB and up
65,536 tokens in 0.35 of 96 GB, beside pplx-decider-v1.3.

Alone, it runs with `docker run` on one or two 24 GB GPUs or one large GPU ([NVIDIA GPU](#nvidia-gpu)).

## How it reads

DiffusionGemma is a discrete diffusion model. It denoises a full canvas of tokens in each
forward pass, instead of writing left to right. OpenJev uses this to read answers, not write them.

OpenJev builds a canvas in which only the answer slots are masked, one token per question:

```
canvas in                 one read-only pass         answer out
  q1: [?]        ──►      P(yes) 0.001        ──►    noul  0.001
  q2: [?]                 P(A) 0.000                 choice "billing"
                          P(B) 0.999                 confidence 0.997
                          P(C) 0.000
  q3: [?]                 P(0) 0.000                 score 1.00
                          P(1) 0.996
                          P(2) 0.004
```

Each label is one token: `yes`/`no` for a `noul`, `A`/`B`/`C` for a choice, `0`/`1`/`2` for a
score. The model never writes into these slots. One read-only pass gives the probability
distribution for each slot, and that distribution **is** the answer. The numbers above are a
real read of "The invoice looks wrong again. Second time this quarter.": not urgent, billing,
mildly annoyed.

The read scores only the label tokens, so an answer cannot go off-schema. The confidence comes
from the model's own distribution, not from a number that the model reports about itself.

If a slot is uncertain (entropy > 0.1), OpenJev reads three more times with fresh noise and
averages the four results. One uncertain question causes a re-read of all the questions in the
request. These extra reads add no tokens to `usage`. Set `samples: 1` to get one read only.
Question ids never go to the model. It sees `q1`, `q2`, `q3`.

The vLLM part is [vllm-project/vllm#57250](https://github.com/vllm-project/vllm/pull/57250),
merged on 2026-09-22. It adds seeded canvases, read-only steps, step caps and pinned canvas
positions for DiffusionGemma. `openjev/engine.py` adapts that PR's `structured_server.py`
example, with async I/O, bounded concurrency and backpressure. The 1.0.0 image runs vLLM 0.34;
the 0.7.0 image pins upstream main at `a3e0243b`. [CHANGELOG.md](../CHANGELOG.md) lists the
DiffusionGemma fixes in each.

## Backends

DiffusionGemma has two backends that serve the same API. Select one by hardware:

| | vLLM (default) | MLX |
|---|---|---|
| Hardware | NVIDIA GPU with 24 GB or more (32k tokens on 24 GB), or two 24 GB GPUs | Apple silicon, about 16 GB free (more in service, see [Apple silicon](#apple-silicon)) |
| Setup | Docker image | `pip install -e '.[mlx]'` |
| Reads | up to 64 in flight | one at a time |
| `images`, `steps` > 1, `think` | yes | yes |
| Text generation | yes | yes, streaming included |

## NVIDIA GPU

On one GPU with more than 24 GB, such as an RTX PRO 6000 Blackwell (sm_120). On 64 GiB and up it
takes 0.35 of the GPU unless told otherwise, to leave room for other models; alone, give it 0.9:

```bash
docker run -d --gpus all --ipc=host -p 127.0.0.1:8080:8080 -e OPENJEV_GPU_UTIL=0.9 \
  -v ~/.cache/huggingface:/root/.cache/huggingface razorback16/openjev-diffusiongemma:1.0.1
```

From 1.0.0 it also runs on 24 GB GPUs such as the RTX 3090 (Ampere, sm_86): over two of them at
the full 65,536-token window,

```bash
docker run -d --gpus all --ipc=host -p 127.0.0.1:8080:8080 \
  -e OPENJEV_VLLM_ARGS="--tensor-parallel-size 2" \
  -v ~/.cache/huggingface:/root/.cache/huggingface razorback16/openjev-diffusiongemma:1.0.1
```

or on one at 32,768 (with compose: `COMPOSE_PROFILES=diffusiongemma`). On a GPU under 64 GiB the
container sets `OPENJEV_PROMPT_LOGPROB_CHUNK=256`, `OPENJEV_MAX_MODEL_LEN=32768` and
`OPENJEV_GPU_UTIL=0.93` itself:

```bash
docker run -d --gpus device=0 --ipc=host -p 127.0.0.1:8080:8080 \
  -v ~/.cache/huggingface:/root/.cache/huggingface razorback16/openjev-diffusiongemma:1.0.1
```

The weights take about 18 GB, and vLLM 0.34 computes prompt logprobs, which OpenJev reads, 1,024
tokens at a time: 1 GiB of fp32 logits over Gemma's 262,144-token vocabulary. On one 24 GB GPU
that leaves no room for a KV cache (measured on an RTX 3090: at 90% there is none, at 95% the
warm-up runs out of memory). `OPENJEV_PROMPT_LOGPROB_CHUNK=256` computes them 256 tokens at a
time instead, a quarter of the memory, and the logprobs are the same. With it, 93% leaves a
36,936-token KV cache. Measured on an RTX 3090 against two: JevBench public 81.4% (83.5% over
two; 226 of 231 top answers agree, the rest low-confidence hard questions, within
DiffusionGemma's own run-to-run noise), and slower, more so under load (see
[speed](speed.md#1x-rtx-3090-diffusiongemma)).

The checkpoint keeps its KV cache in FP8, and the Triton attention backend reads FP8 only on GPUs
with native FP8: compute capability 8.9 and up (Ada, Hopper, Blackwell). On older GPUs, such as
the RTX 3090 or the A100, vLLM refuses to start with it ("FP8 KV cache is not supported by the
Triton attention backend"), so from 1.0.0 the image keeps the KV cache in bf16 there.
`OPENJEV_KV_CACHE_DTYPE` sets it.

The image [`razorback16/openjev-diffusiongemma`](https://hub.docker.com/r/razorback16/openjev-diffusiongemma)
runs vLLM and the API server in one container, on CUDA 13, with the three changes to vLLM in
[Caveats](#caveats). Its 1.0.1 tag is OpenJev 1.0's image on vLLM 0.34 (the same as
`razorback16/openjev:1.0.1` with `OPENJEV_BACKEND=diffusiongemma`). Its 0.7.0 tag, also
`razorback16/openjev:0.7.0`, has the October 2026 vLLM commit that OpenJev 0.7 shipped.

The first start downloads the weights (about 18 GB) into `~/.cache/huggingface`, and compiles
FlashInfer's NVFP4 MoE kernels for your GPU (several minutes; mount `/root/.cache/flashinfer` to
keep them). To build the images yourself, build the shared base first:

```bash
docker build -f docker/Dockerfile.base -t razorback16/openjev-base:cu130-torch2.14 .
docker build -f docker/Dockerfile --target diffusiongemma -t razorback16/openjev-diffusiongemma:1.0.1 .
```

vLLM listens only inside the container. Set `OPENJEV_UPSTREAM` to use a vLLM server that you already run.

Without Docker:

```bash
pip install vllm==0.34.0
V=$(python -c "import importlib.util as u; print(u.find_spec('vllm').submodule_search_locations[0])")
# a choice of more than 128 options needs a larger cap, as in the image
sed -i 's/^MAX_LOGPROB_TOKEN_IDS = 128$/MAX_LOGPROB_TOKEN_IDS = 512/' $V/sampling_params.py
# bidirectional attention inside each image, as in the image
python path/to/openjev/docker/patches/vision_prefix_lm.py $V/model_executor/models/diffusion_gemma.py
vllm serve nvidia/diffusiongemma-26B-A4B-it-NVFP4 --served-model-name dgemma \
  --diffusion-config '{"canvas_length": 64}' --max-logprobs 32 --enable-prefix-caching \
  --async-scheduling --attention-backend TRITON_ATTN \
  --limit-mm-per-prompt '{"image": 8, "video": 0}' \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --override-generation-config '{"max_new_tokens": null}'
pip install -e path/to/openjev && python -m openjev
```

## Performance

A read prefills the whole prompt, so the state length is the main cost. Measured with
[`scripts/bench.py`](../scripts/bench.py) on OpenJev 0.6.0 and an RTX PRO 6000 Blackwell, in codiv's
production setup: this image's defaults plus
`OPENJEV_VLLM_ARGS="--kv-cache-memory-bytes 45097156608"`, a fixed 42 GiB KV cache. Each request asks the three questions of the
[example](../README.md#try-it) with automatic re-reads on, and its state starts with a random nonce,
so no request reuses another's prefill: every read is a full prefill, the worst case. A request is
billed its state plus about 150 tokens. codiv.ai's light production traffic (about 2 req/s) ran at
the same time.

| State tokens | 1 at a time, p50 | req/s at 16 / 32 / 64 at a time | 64 at a time, p50 / p95 |
|---:|---:|---:|---:|
| 49 | 30 ms | 81 / 109 / 130 | 331 / 669 ms |
| 2,047 | 83 ms | 17.7 / 18.5 / 18.6 | 2.9 / 5.4 s |
| 8,191 | 307 ms | 3.7 / 3.8 / 3.8 | 15 / 23 s |
| 32,767 | 1.7 s | 0.6 / 0.6 / 0.6 | 62 / 102 s |
| 63,999 | 4.8 s | 0.2 / 0.2 / 0.2 | 73 / 126 s |

- Up to about 2K tokens, more concurrency buys throughput. Past that the GPU is busy prefilling
  (about 40K prompt tokens/s at 2K tokens, 31K at 8K, 13K at 64K) and more concurrency only
  queues.
- A read that waits more than 120 s for vLLM returns `503` with `retry-after`. With 64K-token
  states that was 4 of 32 requests at 32 at a time, and 37 of 64 at 64 at a time.
- To reproduce: `python scripts/bench.py --url http://127.0.0.1:8080`. Its docstring lists the
  options and the method.

## Apple silicon

A Mac needs no vLLM and no Docker. `OPENJEV_BACKEND=mlx` runs DiffusionGemma inside the OpenJev
process through [MLX](https://github.com/ml-explore/mlx) and
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm). The 4-bit weights need about 16 GB of memory
to load, and more in service (see Memory below).

```bash
pip install -e '.[mlx]'
OPENJEV_BACKEND=mlx python -m openjev     # 127.0.0.1:8080
```

This backend uses the same prompts, canvases and seeds as vLLM. It supports `images`,
`samples`, `sequential`, `steps`, `think` and the automatic re-reads, and it bills the same.
Each step after the first reuses one prefill of the prompt. More steps cost GPU time, not
prompt tokens. The re-reads and `samples` of one request share one vision pass.

Reads run one at a time, so this backend is for local use, not for serving. A 3-question request
takes about 0.2–0.4 s on an M3 Ultra and about 0.39 s on an M4 Max, both with the 4-bit weights.
16 concurrent requests finish at about 4 req/s.

Requests are limited to 32,768 tokens by default, half the 65,536 that vLLM serves. Set
`OPENJEV_MLX_MAX_PROMPT=65536` for the full window, if the Mac has the memory for it: a longer
prompt needs more KV cache and a larger prefill, and we have not measured that.

**Memory.** Loading the 4-bit weights costs about 16 GB. In service, MLX keeps freed GPU buffers in
a pool that grows to the peak working set. On an M4 Pro with 48 GB, one workload grew from
16.6 GB to 36.2 GB. With `OPENJEV_MLX_CACHE_LIMIT_GB=4` it stayed at 23.5 GB, with the same
answers and speed. The limit is off by default, because with the 8-bit or bf16 weights one read
can need more than 4 GB. If you set it, use a value above your working set.

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_MLX_MODEL` | `mlx-community/diffusiongemma-26B-A4B-it-4bit` | MLX weights: a local directory or a Hugging Face id. Also gives the tokenizer. `8bit` and `bf16` builds are also available. |
| `OPENJEV_MLX_MAX_PROMPT` | `32768` | longest request, in tokens, before a 400 (half the vLLM window) |
| `OPENJEV_MLX_CACHE_LIMIT_GB` | unset | limit on the MLX buffer pool, in GB. Unset keeps the MLX default. `0` disables the pool. |
| `OPENJEV_MLX_PROMPT_CACHE` | `12` | cached prefills, in entries. `0` keeps none |

## Caveats

- The image (vLLM 0.34; the 0.7.0 image at an October 2026 commit) makes three changes to vLLM
  for DiffusionGemma. A build fails if one no longer applies.
  - It raises the limit of exact label ids per request from 128 to 512, for choices of up to
    255 options.
  - `docker/patches/vision_prefix_lm.py` gives image tokens bidirectional attention, as the
    checkpoint config asks. Upstream vLLM does this for Gemma4 but not yet for DiffusionGemma.
  - `OPENJEV_PROMPT_LOGPROB_CHUNK` sets how many tokens' prompt logprobs vLLM computes at once
    (vLLM: 1,024), so DiffusionGemma fits one 24 GB GPU.
- Answer quality is the quality of DiffusionGemma 26B-A4B in this mode. Evaluate it on your own
  tasks before you rely on it.
