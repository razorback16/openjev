# OpenJev 1.0: pplx-decider-v1.3 and d1

OpenJev 1.0 runs two models in two containers. The `decider` container serves
[pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) on vLLM 0.34 as
`openjev-1.0`, and passes `d1-2b` requests to the `d1` container, which runs
[d1-2B](https://huggingface.co/LiquidAI/d1-2B) on Liquid AI's own transformers code ([d1](#d1)).
So `:8080` serves both. [The README](../README.md#run-it) shows how to start them;
`OPENJEV_HARDWARE` picks one of the settings files in `docker/hardware`:

| `OPENJEV_HARDWARE` | GPUs | `openjev-1.0` | d1 |
|---|---|---|---|
| `rtx3090x2` | 2x RTX 3090 (24 GB, NVLink) | W8A8 checkpoint, split over both GPUs | d1-2B split over both, about 2.8 GB on each |
| `rtx4090x2` | 2x RTX 4090 (24 GB) | the same as the 3090s (not measured) | the same as the 3090s |
| `rtxpro6000` | 1x RTX PRO 6000 Blackwell (96 GB) | FP8 checkpoint | beside it, 5.4 GB (9.2 GB for d1-3B) |

pplx-decider-v1.3's bf16 weights (49 GiB) do not fit two 24 GB GPUs, and vLLM has no int8 kernels
on Blackwell workstation GPUs (sm_120). So OpenJev 1.0 serves a quantization made for each: int8
(W8A8) for Ampere and Ada, FP8 for Blackwell. Each is a local directory, mounted from
`OPENJEV_MODELS_DIR` (default `./models`) at `/models`. Make them with
[`scripts/decider`](../scripts/decider/README.md). With `OPENJEV_DECIDER_MODEL` empty, a GPU with
60 GB or more serves the release's bf16 weights, downloaded on first start.

All three models take text and up to 8 images. `steps` above 1, `samples` above 1, `think` and
`sequential` get a 400. pplx-decider-v1.3's span extraction (locate) is not served.

## Images

| Image | Serves |
|---|---|
| `razorback16/openjev:1.0.0` | `openjev-1.0`, or DiffusionGemma (`openjev-0.1` and `diffusiongemma-26b`) with `OPENJEV_BACKEND=diffusiongemma` |
| `razorback16/openjev-decider:1.0.0` | the same image, `openjev-1.0` by default |
| `razorback16/openjev-diffusiongemma:1.0.0` | the same image, DiffusionGemma by default |
| `razorback16/openjev-d1:1.0.0` | `d1-2b`, or `d1-3b` with `OPENJEV_BACKEND=d1-3b` |
| `razorback16/openjev-base:cu130-torch2.14` | CUDA 13, Python 3.12 and PyTorch 2.14, the base both images are built on |

The first three are one build (`docker/Dockerfile`, targets `openjev`, `decider` and
`diffusiongemma`), so they share every layer; a container serves one model. A setup that ran
`razorback16/openjev:0.7.0` runs DiffusionGemma on 1.0.0 with `OPENJEV_BACKEND=diffusiongemma`
(0.7's name for it, `vllm`, still works); there `openjev-latest` and the Jev SDKs' names still
mean DiffusionGemma, as in 0.7.

To serve DiffusionGemma beside OpenJev 1.0 and d1 on one `:8080`, on GPUs with room for it (one
RTX PRO 6000 does, two 24 GB GPUs do not), add `docker-compose.diffusiongemma.yml`. The decider
container passes `openjev-0.1` and `diffusiongemma-26b` to it, text generation included:

```bash
OPENJEV_HARDWARE=rtxpro6000 docker compose -f docker-compose.yml -f docker-compose.diffusiongemma.yml up -d
```

## Question layout

`OPENJEV_DECIDER_MODE` picks how a request with several questions is read:

- **`isolated`** (the default) reads the state once for all of the questions, in one sequence:
  the state attends to everything, and each question attends to the state and to itself. This is
  how Perplexity trained the model ([`openjev/decider_isolated.py`](../openjev/decider_isolated.py)
  runs it on vLLM). Eight questions cost about as much as one.
- **`separate`** reads each question on its own, with its own copy of the state, as Perplexity
  measured the model. N questions cost N reads of the state: on the 3090s, an 8k-token state
  with 3 questions takes 6.7 s, and with 8 questions 20 s (2.3 s and 2.5 s isolated).

A request with one question is read the same way in both modes.

## Accuracy

Agreement with Perplexity's own runtime (`pplx_decider`, bf16, separate mode) on 632 requests
(730 answers): JevBench public, public datasets' validation splits, requests of 2 to 8
questions, states of 8k to 24k tokens, and images. Agreement is the share of top answers that
match; Δp is the mean absolute difference of the probabilities.

| GPUs | Checkpoint | Layout | Agreement | Mean \|Δp\| |
|---|---|---|---|---|
| RTX PRO 6000 | bf16 | separate | 99.5% | 0.002 |
| 2x RTX 3090 | W8A8 | separate | 99.3% | 0.006 |
| RTX PRO 6000 | bf16 | isolated | 98.4% | 0.006 |
| 2x RTX 3090 | W8A8 | isolated | 98.6% | 0.009 |
| RTX PRO 6000 | FP8 | isolated | 98.2% | 0.008 |

Isolated mode itself changes about 1.5% of top answers (Perplexity reports 1.5% to 2.2%): the
state also attends to the other questions. Most of the changed answers were close calls. The
quantizations add little to that: on JevBench public (231 questions) bf16 answers 90.9%, FP8 and
W8A8 90.5%, as does Perplexity's own runtime at 90.9%.

## Speed

[speed.md](speed.md) has every model's speed on both setups.

## Settings

The settings files in `docker/hardware` set these; the [general settings](settings.md) apply too.

| Variable | Meaning |
|---|---|
| `OPENJEV_DECIDER_MODEL` | a Hugging Face repo or a local directory. Empty: pplx-decider-v1.3 in bf16, at the revision OpenJev was checked against |
| `OPENJEV_DECIDER_MODE` | `isolated` (default) or `separate` |
| `OPENJEV_DECIDER_MAX_TOKENS` | the longest sequence: state, images and questions (default 32768; Perplexity trained on up to 30,720) |
| `OPENJEV_TENSOR_PARALLEL` | GPUs to split `openjev-1.0` over (default 1) |
| `OPENJEV_KV_CACHE_BYTES` | a fixed KV cache per GPU, for GPUs shared with d1. Empty: vLLM sizes it from `OPENJEV_GPU_UTIL` |
| `OPENJEV_CUSTOM_ALL_REDUCE` | `0` for NCCL in all of tensor parallelism's all-reduces, needed with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |

## d1

The `d1` container runs [d1-2B](https://huggingface.co/LiquidAI/d1-2B) or
[d1-3B](https://huggingface.co/LiquidAI/d1-3B) in bf16 on Liquid AI's own transformers code,
which ships with the weights (`trust_remote_code`, at a revision pinned in `openjev/d1.py`). d1
reads all of a request's questions in one pass. OpenJev batches concurrent requests into one
forward pass, up to 8,192 tokens in all.

Before `/health` answers, the server compiles the model with `torch.compile`, one layer at a
time, and reads a grid of request shapes, so a real request does not wait for a compile. A shape
the warm-up missed is read without compiling. The first start compiles for a few minutes. The
`d1-cache` volume keeps the kernels, and later starts take under a minute. After the warm-up, d1
limits its GPU memory to the warm-up's peak plus 0.25 GiB, so it never takes memory that
OpenJev 1.0 needs. A request that does not fit in the limit gets a 529.

GPU memory, `nvidia-smi`'s value with the CUDA context: d1-2B 5.4 GB on one GPU, or about 2.8 GB
on each of two, about as fast as on one; d1-3B 9.2 GB. On two RTX 3090s beside OpenJev 1.0,
under 8k- to 28k-token decider requests and d1 traffic together, neither model ran out of
memory, with about 0.8 GB free on each GPU at the peak.

`OPENJEV_D1=d1-3b docker compose up -d` runs d1-3B in place of d1-2B: 3.1B parameters and up to
32,768 tokens a request. d1-3B runs on one GPU only, and its 9.2 GB do not fit beside OpenJev 1.0
on 24 GB GPUs. Name one GPU with `OPENJEV_DEVICE` (for example `cuda:1`), or run it on the
RTX PRO 6000.

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_D1` | `d1-2b` | in `docker-compose.yml`, the d1 the stack runs: `d1-2b` or `d1-3b` |
| `OPENJEV_DEVICE` | the first GPU | the device, such as `cuda:1`. Two, such as `cuda:0,cuda:1`, split d1-2B's layers over both GPUs (d1-3B refuses to start). `openjev-1.0` ignores it |
| `OPENJEV_D1_MAX_TOKENS` | the model's: 8192 for d1-2B, 32768 for d1-3B | the longest request, images and questions included. A longer one gets a 400 |
| `OPENJEV_D1_BATCH_TOKENS` | `8192` | the most tokens of concurrent requests read in one forward pass |
| `OPENJEV_D1_WORKERS` | `3` | batches prepared at once. Their forward passes take turns on the GPU |
| `OPENJEV_D1_GPU_MEMORY` | unset | GPU memory limit in GiB, shared by the GPUs it runs on. Unset: the warm-up's peak plus 0.25 GiB on each |
| `OPENJEV_D1_COMPILE` | `warm` | `warm` compiles the warm-up's shapes and reads any other without compiling. `always` compiles any other shape too: that request waits, and the log names the shape. `off` never compiles: a faster start, and on the RTX PRO 6000 50% to 80% of the throughput on text |
| `OPENJEV_D1_MODEL` | Liquid AI's checkpoint, pinned | other weights on the same code: a Hugging Face repo, `repo@revision`, or a local directory |
