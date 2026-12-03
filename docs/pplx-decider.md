# pplx-decider-v1.3 (`pplx-decider-v1.3`)

Perplexity's [pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3), the
default model of OpenJev 1.0 (`openjev-latest`), and one of its two top models beside
[DiffusionGemma](diffusiongemma.md). OpenJev 1.0's compose runs the two in their own containers:
the `decider` container serves pplx-decider-v1.3 on vLLM 0.34 and passes DiffusionGemma's requests
to the `diffusiongemma` container, so `:8080` serves both. [The README](../README.md#run-it) shows
how to start them; `OPENJEV_HARDWARE` picks a folder in `docker/hardware`, with a settings file for
each model:

| `OPENJEV_HARDWARE` | GPUs | `pplx-decider-v1.3` | DiffusionGemma |
|---|---|---|---|
| `rtx3090x2` | 2x RTX 3090 (24 GB) | int4 (W4A16 GPTQ) checkpoint on GPU 0, 32,768 tokens | on GPU 1, 32,768 tokens |
| `rtx4090x2` | 2x RTX 4090 (24 GB) | the same as the 3090s (not measured) | the same as the 3090s |
| `rtxpro6000` | 1x RTX PRO 6000 Blackwell (96 GB) | FP8 checkpoint, half the GPU | beside it, 65,536 tokens |
| `rtx3090`, `rtx4090` | 1x RTX 3090 or 4090 (24 GB) | int4 checkpoint, alone: `docker compose up -d solo` | or this one alone: `OPENJEV_SOLO=diffusiongemma-26b` |

pplx-decider-v1.3's bf16 weights (49 GiB) do not fit a 24 GB GPU, and vLLM has no int8 kernels
on Blackwell workstation GPUs (sm_120). So OpenJev 1.0 serves a quantization made for each.

On **one 24 GB GPU** (`rtx3090x2`, `rtx4090x2`, and alone with `rtx3090`, `rtx4090`) it serves
[razorback16/pplx-decider-v1.3-W4A16-GPTQ](https://huggingface.co/razorback16/pplx-decider-v1.3-W4A16-GPTQ): int4
weights made with GPTQ on Decider's own prompts (15 GiB), at the full 32,768 tokens, downloaded on first start.
On an RTX 3090 it reads about half as fast as int8 over two GPUs (1k-token state: 717 ms against 323 ms) and
agrees with bf16 0.7 points less often (accuracy below). `OPENJEV_KV_CACHE_BYTES` matters there: the
full-attention layers keep no KV cache, and 0.8 GB holds the Gated DeltaNet state of 8 sequences, but vLLM's
own sizing at 32k leaves none and refuses to start.

On **one RTX PRO 6000** it serves an FP8 checkpoint (31 GiB), a local directory mounted from
`OPENJEV_MODELS_DIR` (default `./models`) at `/models`; make it with
[`scripts/decider`](../scripts/decider/README.md). With `OPENJEV_DECIDER_MODEL` empty, a GPU with
60 GB or more serves the release's bf16 weights, downloaded on first start.

**pplx-decider-v1.3 alone on two 24 GB GPUs** reads twice as fast as on one, with an int8 (W8A8)
checkpoint made by `scripts/decider` and split over both (Ampere and Ada have int8 tensor cores).
Measured on two RTX 3090s with NVLink: 98.6% agreement, 1k-token state 323 ms. Its settings, for a
`docker run` of `razorback16/openjev:1.0.0` with nothing else on the GPUs:

```bash
OPENJEV_DECIDER_MODEL=/models/pplx-decider-v1.3-W8A8-sq80-gdn16 OPENJEV_TENSOR_PARALLEL=2
OPENJEV_DECIDER_MAX_TOKENS=32768 OPENJEV_MAX_NUM_SEQS=16 OPENJEV_GPU_UTIL=0.80
OPENJEV_KV_CACHE_BYTES=1500000000 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OPENJEV_CUSTOM_ALL_REDUCE=0 NCCL_MIN_NCHANNELS=8
```

Expandable segments keep a 32k-token prefill from failing on fragmentation; vLLM's custom all-reduce
can't run with them, so NCCL does all the all-reduces (over NVLink on the 3090s; the 4090 has no
peer-to-peer, so they go through host memory).

pplx-decider-v1.3 takes text and up to 8 images. `steps` above 1, `samples` above 1, `think` and
`sequential` get a 400. pplx-decider-v1.3's span extraction (locate) is not served.

## Images

| Image | Serves |
|---|---|
| `razorback16/openjev:1.0.0` | `pplx-decider-v1.3`, or DiffusionGemma (`diffusiongemma-26b`) with `OPENJEV_BACKEND=diffusiongemma` |
| `razorback16/openjev-decider:1.0.0` | the same image, `pplx-decider-v1.3` by default |
| `razorback16/openjev-diffusiongemma:1.0.0` | the same image, DiffusionGemma by default |
| `razorback16/openjev-d1:1.0.0` | `d1-2b`, or `d1-3b` with `OPENJEV_BACKEND=d1-3b` ([d1](d1.md)) |
| `razorback16/openjev-base:cu130-torch2.14` | CUDA 13, Python 3.12 and PyTorch 2.14, the base they are built on |

The first three are one build (`docker/Dockerfile`, targets `openjev`, `decider` and
`diffusiongemma`), so they share every layer; a container serves one model. A setup that ran
`razorback16/openjev:0.7.0` runs DiffusionGemma on 1.0.0 with `OPENJEV_BACKEND=diffusiongemma`
(0.7's name for it, `vllm`, still works); there `openjev-latest` and the Jev SDKs' names still
mean DiffusionGemma, as in 0.7.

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
| 1x RTX 3090 | W4A16 GPTQ | isolated | 97.7% | 0.014 |

Isolated mode itself changes about 1.5% of top answers (Perplexity reports 1.5% to 2.2%): the
state also attends to the other questions. Most of the changed answers were close calls. The
quantizations add little to that: on JevBench public (231 questions) bf16 answers 90.9%, FP8 and
W8A8 90.5%, W4A16 GPTQ 89.6%, and Perplexity's own runtime 90.9%.

## Speed

[speed.md](speed.md) has every model's speed on both setups.

## Settings

The settings files in `docker/hardware` set these; the [general settings](settings.md) apply too.

| Variable | Meaning |
|---|---|
| `OPENJEV_DECIDER_MODEL` | a Hugging Face repo or a local directory. Empty: pplx-decider-v1.3 in bf16, at the revision OpenJev was checked against |
| `OPENJEV_DECIDER_MODE` | `isolated` (default) or `separate` |
| `OPENJEV_DECIDER_MAX_TOKENS` | the longest sequence: state, images and questions (default 32768; Perplexity trained on up to 30,720) |
| `OPENJEV_TENSOR_PARALLEL` | GPUs to split `pplx-decider-v1.3` over (default 1) |
| `OPENJEV_KV_CACHE_BYTES` | a fixed cache per GPU (in vLLM's terms the KV cache; for pplx-decider-v1.3 it holds the Gated DeltaNet state). Empty: vLLM sizes it from `OPENJEV_GPU_UTIL` |
| `OPENJEV_CUSTOM_ALL_REDUCE` | `0` for NCCL in all of tensor parallelism's all-reduces, needed with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
