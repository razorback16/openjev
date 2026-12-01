# OpenJev

**Fast, calibrated, typed decisions from an open model.** OpenJev is an open-source
"System One" decision server. Send it a state and typed questions (yes/no, choice, score). It
returns a probability and a confidence for each answer, in a fraction of a second. It reads the
answers directly from the model's probabilities and parses no text, so an answer cannot go
off-schema. Questions can also ask about images.

OpenJev uses the same wire API as TypeSafe's
[Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev), so their SDKs work with it
unchanged. It also answers OpenAI's [Decisions API](#openai-decisions-api), so the OpenAI SDKs'
`client.decisions.create` works too.

OpenJev 1.0 serves Perplexity's [pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3)
(27B, Apache-2.0) as `openjev-1.0`, and Liquid AI's [d1-2B](https://huggingface.co/LiquidAI/d1-2B)
as `d1-2b`, on two 24 GB GPUs (RTX 3090 or 4090) or one RTX PRO 6000. See [OpenJev 1.0](#openjev-10).
OpenJev 0.7's models (DiffusionGemma, Laya, Verdict, CLM, JevK5, Clef) still run from their
0.7 images: see [OpenJev 0.7's models](#run-openjev-07s-models).

> **Hosted for free on [Codiv](https://codiv.ai)**, an inference platform for open System One
> models. Sign up and get 100M input tokens, no card required. `https://api.codiv.ai/v1/systemone`

OpenJev is an independent project. It is not affiliated with or endorsed by TypeSafe AI.

## Models

| Model id | Model | Size | Input | Choices | Image |
|---|---|---|---|---|---|
| `openjev-latest` (`openjev-1.0`) | [pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) by Perplexity: Qwen3.8-27B with a readout head | 27B | text and images, 32,768 tokens | up to 255 | `razorback16/openjev:1.0.0` |
| `d1-2b` | [d1-2B](https://huggingface.co/LiquidAI/d1-2B) by Liquid AI: LFM3-VL-2B, its questions read as a set | 1.9B | text and images, 8,192 tokens | up to 255 | `razorback16/openjev-d1:1.0.0` |
| `d1-3b` | [d1-3B](https://huggingface.co/LiquidAI/d1-3B) by Liquid AI: the same on LFM2.5-VL-3B. Self-hosted only: codiv.ai serves d1-2B | 3.1B | text and images, 32,768 tokens | up to 255 | `razorback16/openjev-d1:1.0.0` with `OPENJEV_BACKEND=d1-3b` |

OpenJev 0.7's models are no longer the default, and [codiv.ai](https://codiv.ai) no longer
serves them. DiffusionGemma runs in OpenJev 1.0's image too ([Images](#images)); the others keep
their 0.7 images (`docker-compose.0.7.yml`):

| Model id | Model | Size | Input | Choices | Runs on |
|---|---|---|---|---|---|
| `openjev-0.1` | [DiffusionGemma 26B-A4B](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4) (NVIDIA / Google), read as a diffusion canvas | 26B total, 4B active | text and images | up to 255 | vLLM (NVIDIA GPU) or MLX (Apple silicon) |
| `laya-1.0` | [Laya](https://github.com/NandhaKishorM/laya) by Nandakishor M / Convai Innovations | 421M | text, 1,024 tokens | up to 255 | PyTorch, GPU or CPU |
| `verdict-1.4` | [Verdict](https://github.com/Heman10x-NGU/Verdict-open-jev) by Heman10x | 151M | text, 512 tokens | up to 24 | PyTorch, GPU or CPU |
| `clm-v0.1` | [CLM](https://github.com/Contrastive-LM/CLM) by Contrastive-LM: contrastive heads over Qwen3-8B | 8B + 2 × 9.4M | text, 2,048 tokens | up to 255 | vLLM (NVIDIA GPU) |
| `jevk5-0.3` | [JevK5](https://github.com/allebee/jevk5) by Alibi Serikbay: Qwen3.5-4B with a distilled LoRA, read by its answer letters | 4B | text, 16,384 tokens | up to 255 | vLLM (NVIDIA GPU) |
| `clef-1.0` | [Clef](https://huggingface.co/Cloudflare/clef) by Cloudflare: Qwen3.8-27B with a joint schema head, NVFP4 | 27B | text and images, 16,384 tokens | up to 255 | vLLM (NVIDIA Blackwell) |
| `clef-flash-1.0` | [Clef-flash](https://huggingface.co/Cloudflare/clef-flash) by Cloudflare: Clef on Qwen3.5-9B, NVFP4 | 9B | text and images, 16,384 tokens | up to 255 | vLLM (NVIDIA Blackwell) |

Their images: `razorback16/openjev-diffusiongemma:1.0.0` (DiffusionGemma on vLLM 0.34; its 0.7
image, `openjev-diffusiongemma:0.7.0` or `openjev:0.7.0`, still runs), `openjev-laya:0.7.0`,
`openjev-verdict:0.7.0`, `openjev-clm:0.7.0`, `openjev-jevk5:0.7.1` and `openjev-clef:0.7.2`.
`diffusiongemma-26b` is the same DiffusionGemma for [text generation](#text-generation). All
0.7 weights are Apache-2.0. Laya, Verdict, CLM, JevK5 and Clef are other people's models: see
[Small encoder models](#small-encoder-models), [CLM](#clm), [JevK5](#jevk5) and [Clef](#clef) for
details and credit.

## Try it

```bash
pip install typesafe-sdk
export TYPESAFE_BASE_URL=https://api.codiv.ai   # or http://127.0.0.1:8080 for your own server
export TYPESAFE_API_KEY=sk-codiv-...
```

```python
from typesafe_sdk import TypeSafeClient

client = TypeSafeClient()
r = client.system_one(
    "Everything is down and we have a demo with our biggest client at noon.",
    {
        "urgent": {"type": "noul", "instructions": "Does the customer need a reply within the hour?"},
        "team":   {"type": "choice", "instructions": "Which team should handle it?",
                   "criteria": {"outage": "service down", "billing": "charges, refunds", "feature": "requests, how-to"}},
        "tone":   {"type": "score", "instructions": "How upset is the customer?",
                   "criteria": ["calm", "annoyed", "furious"]},
    },
)
r.nouls["urgent"].noul        # 1.00
r.choices["team"].choice      # "outage", confidence 1.00
r.scores["tone"].score        # 2.00 (expected level, 0-indexed)
```

Or with curl:

```bash
curl https://api.codiv.ai/v1/systemone \
  -H "Authorization: Bearer $TYPESAFE_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "openjev-latest", "state": "I was charged twice this month.",
       "questions": {"is_billing": {"type": "noul", "instructions": "Is this a billing issue?"}}}'
```

## API

| | |
|---|---|
| `POST /v1/systemone` | `{state, model, questions}` → `{model, answers, usage}` |
| `POST /v1/decisions` | OpenAI's [Decisions API](https://developers.openai.com/api/docs/guides/decisions): `{model, input, questions: [...]}` → `{model, answers: [...], usage}` ([below](#openai-decisions-api)) |
| `POST /v1/chat/completions` | OpenAI-style text generation with model `diffusiongemma-26b`, on a server that runs DiffusionGemma ([below](#text-generation)) |
| `GET /v1/models` | the models the server runs: `openjev-1.0` and its alias `openjev-latest`, and `d1-2b` through `OPENJEV_MODEL_ROUTES`. The server also accepts `jev-latest` and `jev-preview`, so TypeSafe SDK defaults work; a server that runs another model alone maps them to that model. |

Question types:

- **`noul`** (yes/no): takes optional `criteria: {true, false}`. Returns `{noul: P(yes)}`.
- **`choice`**: takes `criteria: {name: description}`. Returns `{choice, probabilities, confidence}`.
- **`score`**: takes `criteria: [level0, level1, …]` (1–10 levels; a single level is answered
  directly, as for a choice with one option). Returns `{score: Σ i·pᵢ, legend, probabilities, confidence}`.

`confidence` is `1 − H(p)/ln K`: 1 when the model is certain, 0 when the distribution is
uniform. `usage.input_tokens` counts prompt tokens, image tokens included.
`usage.output_tokens` is 0 unless you set `think`.

Each response has a `Server-Timing` header:

```
server-timing: model;dur=41.2, server;dur=2.8, total;dur=44.0
```

`model` is the time spent on the model, summed over the request's reads. It can be more than
`total` when reads run in parallel. `server` is the remaining time: schema compile,
tokenization, validation and serialization. Neither includes your network.

Errors use the same shapes as Jev, checked against the live API:

- `422` with a FastAPI validation list for a field of the wrong shape.
- `400` with a plain-text reason for a question the server cannot ask (no options, too many
  options, or too many score levels).
- `400` `api_usage_error` for an unknown model or question type.
- `{"detail": {"error_type", "message"}}` for auth errors (`401`/`403`).
- `429` for rate limits. `529` when the server is overloaded.

Differences from Jev:

- Model names are OpenJev's own. `jev-latest` and `jev-preview` are aliases. A pinned Jev
  version such as `jev-1.13.0` gets `400` `Unknown model`.
- OpenJev 1.0 reads all of a request's questions at once. DiffusionGemma (0.7) reads them in
  chunks of about 12 per read, which run in parallel.

### Extensions

These optional request fields are OpenJev additions. A request without them behaves exactly
like Jev. TypeSafe's SDKs never send them. They come from the example server in
vllm-project/vllm#57250. Every image model takes `images`; the other four are DiffusionGemma's,
and the other models answer them with a 400.

| Field | Values | What it does | Cost |
|---|---|---|---|
| `images` | up to 8 | Images for the questions, placed before the state. Each is a `data:image/...;base64,` URL or `{"content_type", "base64"}`. JPEG, PNG, WebP or GIF, 5 MB each. | input tokens by the image's size (about 280 for DiffusionGemma) |
| `steps` | 1–8, default 1 | Denoise steps per read. More steps let the answers settle against each other. | same tokens, more GPU time |
| `samples` | 1–32 | Read N times with different noise and average. This replaces the automatic re-reads. `samples: 1` gives one read, the fastest answer. | N × input tokens |
| `think` | 0–4096 tokens | The model writes a thought, then reads the answers after it. The number is a hard cap, and a longer thought is cut. Give multi-step problems 512 or more. | input tokens twice, plus the thought as output tokens |
| `sequential` | `true` | For long question lists: read the chunks in order. Each chunk sees the answers before it. | one read per chunk, in series |

```bash
curl https://api.codiv.ai/v1/systemone \
  -H "Authorization: Bearer $TYPESAFE_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "openjev-latest", "state": "Look at the photo.",
       "images": ["data:image/jpeg;base64,/9j/4AAQ..."],
       "questions": {"hotdog": {"type": "noul", "instructions": "The photo shows a hot dog"}}}'
```

`think` and `sequential` need a text state. A request that combines them with `images` gets a 400.

### OpenAI Decisions API

`POST /v1/decisions` takes OpenAI's
[Decisions API](https://developers.openai.com/api/docs/guides/decisions) request, so the OpenAI
SDKs work with it unchanged. Point them at the server and name an OpenJev model:

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.codiv.ai/v1", api_key="sk-codiv-...")
d = client.decisions.create(
    model="openjev-latest",
    input="I was charged twice this month.",
    questions=[
        {"type": "predicate", "name": "is_billing", "instructions": "Is this a billing issue?"},
        {"type": "choice", "name": "team", "instructions": "Which team should handle it?",
         "choices": [{"value": "billing", "description": "charges, refunds"},
                     {"value": "outage", "description": "service down"}]},
        {"type": "score", "name": "tone", "instructions": "How upset is the customer?",
         "levels": [{"label": "calm"}, {"label": "annoyed"}, {"label": "furious"}]},
    ],
)
d.answers[0].probability  # P(yes)
```

It is the same read as `/v1/systemone`, and the same questions get the same answers:

| Decisions | `/v1/systemone` |
|---|---|
| `input`: a string, or `user` messages of `input_text` and `input_image` parts | `state` (texts joined by blank lines) and `images` |
| `predicate` → `{probability}` | `noul` |
| `choice` with `choices: [{value, description}]` → `{choice, probabilities: [{value, probability}], confidence}` | `choice` |
| `score` with `levels: [{label, description}]` → `{score, probabilities: [{value, label, probability}], confidence}` | `score`; the model reads each level as `label: description` |

Answers come back in question order, with their `name` when the question has one. Images must
be inline `data:` URLs, with the same limits as `images`. Choice values may be strings or
booleans. OpenJev never refuses a question, so no answer is a `refusal`.
`usage.output_tokens_details.reasoning_tokens` counts a `think` thought, and cached tokens are
always 0. The [extensions](#extensions) work here too. Errors use OpenAI's
`{"error": {message, type, param, code}}`, all with status 400 for a request the server cannot
answer. Auth errors keep Jev's shape. OpenJev serves no `gpt-6-luna`: name an OpenJev model.

### Text generation

`POST /v1/chat/completions` generates text with DiffusionGemma, OpenAI style, on a server that
runs it (or routes to one). Use model `diffusiongemma-26b`. It supports streaming and tools. The server ignores sampling fields
(`temperature`, `seed`, penalties and similar) because vLLM refuses them for diffusion models.
`max_tokens` defaults to 1024, with a cap of 8192. At most 8 generations run at once, so reads
always have room. The MLX backend ignores `tools` and `logprobs` and does not return the thought.

## OpenJev 1.0

OpenJev 1.0 runs two models in two containers. The `decider` container serves
[pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) on vLLM 0.34, as
`openjev-1.0`, and passes `d1-2b` requests to the `d1` container, which runs
[d1-2B](https://huggingface.co/LiquidAI/d1-2B) on Liquid AI's own transformers code ([d1](#d1)).
So `:8080` serves both. Pick your GPUs' settings with `OPENJEV_HARDWARE`, one of the files in
`docker/hardware`:

```bash
git clone https://github.com/razorback16/openjev && cd openjev
OPENJEV_HARDWARE=rtx3090x2 docker compose up -d     # or rtx4090x2, rtxpro6000
curl localhost:8080/v1/models
```

| `OPENJEV_HARDWARE` | GPUs | OpenJev 1.0 | d1 |
|---|---|---|---|
| `rtx3090x2` | 2x RTX 3090 (24 GB, NVLink) | W8A8 checkpoint, split over both GPUs | d1-2B split over both, about 2.8 GB on each |
| `rtx4090x2` | 2x RTX 4090 (24 GB) | the same as the 3090s (not measured) | the same as the 3090s |
| `rtxpro6000` | 1x RTX PRO 6000 Blackwell (96 GB) | FP8 checkpoint | beside it, 5.4 GB (9.2 GB for d1-3B) |

pplx-decider-v1.3's bf16 weights (49 GiB) do not fit two 24 GB GPUs, and vLLM has no int8 kernels
on Blackwell workstation GPUs (sm_120). So OpenJev 1.0 serves a quantization made for each: int8
(W8A8) for Ampere and Ada, FP8 for Blackwell. Each is a local directory, mounted from
`OPENJEV_MODELS_DIR` (default `./models`) at `/models`. Make them with
[`scripts/decider`](scripts/decider/README.md). With `OPENJEV_DECIDER_MODEL` empty, a GPU with
60 GB or more serves the release's bf16 weights, downloaded on first start.

### Images

| Image | Serves |
|---|---|
| `razorback16/openjev:1.0.0` | `openjev-1.0`, or DiffusionGemma (`openjev-0.1` and `diffusiongemma-26b`) with `OPENJEV_BACKEND=diffusiongemma` |
| `razorback16/openjev-decider:1.0.0` | the same image, `openjev-1.0` by default |
| `razorback16/openjev-diffusiongemma:1.0.0` | the same image, DiffusionGemma by default |
| `razorback16/openjev-d1:1.0.0` | `d1-2b`, or `d1-3b` with `OPENJEV_BACKEND=d1-3b`, on transformers |
| `razorback16/openjev-base:cu130-torch2.14` | CUDA 13, Python 3.12 and PyTorch 2.14, the base both images are built on |

The first three are one build (`docker/Dockerfile`, targets `openjev`, `decider` and
`diffusiongemma`) on one vLLM, so they share every layer; a container serves one model. A setup
that ran `razorback16/openjev:0.7.0` runs DiffusionGemma on 1.0.0 with
`OPENJEV_BACKEND=diffusiongemma` (0.7's name for it, `vllm`, still works); there `openjev-latest`
and the Jev SDKs' names still mean DiffusionGemma, as in 0.7.

To serve DiffusionGemma beside OpenJev 1.0 and d1 on one `:8080`, on GPUs with room for it (one
RTX PRO 6000 does, two 24 GB GPUs do not), add `docker-compose.diffusiongemma.yml`. The decider
container passes `openjev-0.1` and `diffusiongemma-26b` to it, text generation included:

```bash
OPENJEV_HARDWARE=rtxpro6000 docker compose -f docker-compose.yml -f docker-compose.diffusiongemma.yml up -d
```

### Question layout

`OPENJEV_DECIDER_MODE` picks how a request with several questions is read:

- **`isolated`** (the default) reads the state once for all of the questions, in one sequence:
  the state attends to everything, and each question attends to the state and to itself. This is
  how Perplexity trained the model ([`openjev/decider_isolated.py`](openjev/decider_isolated.py)
  runs it on vLLM). Eight questions cost about as much as one.
- **`separate`** reads each question on its own, with its own copy of the state, as Perplexity
  measured the model. N questions cost N reads of the state.

A request with one question is read the same way in both modes.

### Accuracy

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
quantizations add little to that.

### Speed

Median latency at one request at a time, and requests per second at 16 at a time, in isolated
mode. States are JevBench text; the image is 1,600 × 1,000 pixels.

| State | Questions | 2x RTX 3090 (W8A8) | RTX PRO 6000 (FP8) |
|---|---|---|---|
| 1k tokens | 3 | 0.36 s, 3.3 req/s | 0.18 s, 5.3 req/s |
| 1k tokens | 8 | 0.43 s, 2.3 req/s | 0.24 s, 3.5 req/s |
| 4k tokens | 3 | 1.20 s, 0.92 req/s | 0.66 s, 1.3 req/s |
| 8k tokens | 3 | 2.25 s, 0.46 req/s | 1.33 s, 0.72 req/s |
| 8k tokens | 8 | 2.51 s, 0.44 req/s | 1.48 s, 0.67 req/s |
| 16k tokens | 3 | 5.4 s, 0.21 req/s | 3.1 s, 0.34 req/s |
| 1k tokens and an image | 3 | 0.80 s, 1.4 req/s | 0.44 s, 2.1 req/s |

In separate mode on the 3090s, an 8k-token state with 3 questions takes 6.7 s, and with 8
questions 20 s. [d1](#d1) has its own numbers.

### OpenJev 1.0 settings

The settings files in `docker/hardware` set these; the [general settings](#settings) apply too.

| Variable | Meaning |
|---|---|
| `OPENJEV_DECIDER_MODEL` | a Hugging Face repo or a local directory. Empty: pplx-decider-v1.3 in bf16, at the revision OpenJev was checked against |
| `OPENJEV_DECIDER_MODE` | `isolated` (default) or `separate` |
| `OPENJEV_DECIDER_MAX_TOKENS` | the longest sequence: state, images and questions (default 32768; Perplexity trained on up to 30,720) |
| `OPENJEV_TENSOR_PARALLEL` | GPUs to split OpenJev 1.0 over (default 1) |
| `OPENJEV_KV_CACHE_BYTES` | a fixed KV cache per GPU, for GPUs shared with d1. Empty: vLLM sizes it from `OPENJEV_GPU_UTIL` |
| `OPENJEV_CUSTOM_ALL_REDUCE` | `0` for NCCL in all of tensor parallelism's all-reduces, needed with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| `OPENJEV_DEVICE` | where d1 runs: `cuda:1`, or `cuda:0,cuda:1` to split d1-2B over two GPUs ([d1](#d1)). OpenJev 1.0 ignores it |

All three models take text and up to 8 images. `steps` above 1, `samples` above 1, `think` and
`sequential` get a 400. pplx-decider-v1.3's span extraction (locate) is not served.

### d1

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

`OPENJEV_D1=d1-3b docker compose up -d` runs d1-3B in place of d1-2B: 3.1B parameters and up to
32,768 tokens a request. d1-3B runs on one GPU only, and its 9.2 GB do not fit beside OpenJev 1.0
on 24 GB GPUs. Name one GPU with `OPENJEV_DEVICE` (for example `cuda:1`), or run it on the
RTX PRO 6000.

Measured with JevBench text states and a 1,600 × 1,000 image. Each cell gives the median latency
at one request at a time, then requests per second at 32 at a time. The 3090s were measured from
another machine on the LAN.

| Request | d1-2B, 2x RTX 3090 (split) | d1-2B, RTX PRO 6000 | d1-3B, RTX PRO 6000 |
|---|---|---|---|
| 100 tokens, 1 question | 64 ms, 104 req/s | 7 ms, 279 req/s | 7 ms, 238 req/s |
| 100 tokens, 4 questions | 72 ms, 60 req/s | 10 ms, 160 req/s | 12 ms, 88 req/s |
| 1k tokens, 1 question | 82 ms, 25 req/s | 16 ms, 68 req/s | 23 ms, 46 req/s |
| 1k tokens, 4 questions | 87 ms, 22 req/s | 19 ms, 57 req/s | 27 ms, 36 req/s |
| 4k tokens, 1 question | 161 ms, 8.0 req/s | 51 ms, 21 req/s | 72 ms, 13 req/s |
| 1k tokens and an image | 212 ms, 7.5 req/s | 74 ms, 21 req/s | 138 ms, 10 req/s |

GPU memory, `nvidia-smi`'s value with the CUDA context: d1-2B 5.4 GB on one GPU, or about 2.8 GB
on each of two; d1-3B 9.2 GB. One RTX 3090 holding all of d1-2B is about as fast as two. On two
RTX 3090s beside OpenJev 1.0, under 8k- to 28k-token decider requests and d1 traffic together,
neither model ran out of memory, with about 0.8 GB free on each GPU at the peak. On JevBench public
(231 questions), d1-2B answers 76.6% and d1-3B 74.9%.

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_D1` | `d1-2b` | in `docker-compose.yml`, the d1 the stack runs: `d1-2b` or `d1-3b` |
| `OPENJEV_DEVICE` | the first GPU | the device, such as `cuda:1`. Two, such as `cuda:0,cuda:1`, split d1-2B's layers over both GPUs (d1-3B refuses to start) |
| `OPENJEV_D1_MAX_TOKENS` | the model's: 8192 for d1-2B, 32768 for d1-3B | the longest request, images and questions included. A longer one gets a 400 |
| `OPENJEV_D1_BATCH_TOKENS` | `8192` | the most tokens of concurrent requests read in one forward pass |
| `OPENJEV_D1_WORKERS` | `3` | batches prepared at once. Their forward passes take turns on the GPU |
| `OPENJEV_D1_GPU_MEMORY` | unset | GPU memory limit in GiB, shared by the GPUs it runs on. Unset: the warm-up's peak plus 0.25 GiB on each |
| `OPENJEV_D1_COMPILE` | `warm` | `warm` compiles the warm-up's shapes and reads any other without compiling. `always` compiles any other shape too: that request waits, and the log names the shape. `off` never compiles: a faster start, and on the RTX PRO 6000 50% to 80% of the throughput on text |
| `OPENJEV_D1_MODEL` | Liquid AI's checkpoint, pinned | other weights on the same code: a Hugging Face repo, `repo@revision`, or a local directory |

## How DiffusionGemma reads (0.7)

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
the 0.7.0 image pins upstream main at `a3e0243b`. [CHANGELOG.md](CHANGELOG.md) lists the
DiffusionGemma fixes in each.

## Run OpenJev 0.7's models

OpenJev 0.7's models run from their 0.7 images, with `docker-compose.0.7.yml` in place of
`docker-compose.yml` in the commands below. DiffusionGemma has two backends that serve the
same `/v1/systemone`. Select one by hardware:

| | vLLM (default) | MLX |
|---|---|---|
| Hardware | NVIDIA GPU, 24 GB or more | Apple silicon, about 16 GB free (more in service, see [Apple silicon](#apple-silicon)) |
| Setup | Docker image | `pip install -e '.[mlx]'` |
| Reads | up to 64 in flight | one at a time |
| `images`, `steps` > 1, `think` | yes | yes |
| Text generation | yes | yes, streaming included |

### NVIDIA GPU

You need an NVIDIA GPU with at least 24 GB of memory for the NVFP4 checkpoint. We tested on an
RTX PRO 6000 Blackwell (sm_120).

The image [`razorback16/openjev-diffusiongemma`](https://hub.docker.com/r/razorback16/openjev-diffusiongemma)
runs vLLM and the API server in one container, on CUDA 13: from 1.0.0, vLLM 0.34, the vLLM of
OpenJev 1.0's image (`razorback16/openjev:1.0.0` with `OPENJEV_BACKEND=diffusiongemma` is the same
image), with the two changes in [Caveats](#caveats). Its 0.7.0 tag, also
`razorback16/openjev:0.7.0`, has the October 2026 vLLM commit that OpenJev 0.7 shipped.

```bash
git clone https://github.com/razorback16/openjev && cd openjev
docker compose -f docker-compose.0.7.yml up -d   # OpenJev 0.7, with Laya and Verdict, on 127.0.0.1:8080
curl localhost:8080/v1/models
```

Or without compose:

```bash
docker run -d --gpus all --ipc=host -p 127.0.0.1:8080:8080 \
  -v ~/.cache/huggingface:/root/.cache/huggingface razorback16/openjev-diffusiongemma:1.0.0
```

The first start downloads the weights (about 18 GB) into `~/.cache/huggingface`, and compiles
FlashInfer's NVFP4 MoE kernels for your GPU (several minutes; mount `/root/.cache/flashinfer` to
keep them). To build the images yourself, build the shared base first:

```bash
docker build -f docker/Dockerfile.base -t razorback16/openjev-base:cu130-torch2.14 .
docker build -f docker/Dockerfile --target diffusiongemma -t razorback16/openjev-diffusiongemma:1.0.0 .
# the 0.7 images start from the torch 2.13 base
docker build -f docker/Dockerfile.base --build-arg TORCH_VERSION=2.13.0 -t razorback16/openjev-base:cu130-torch2.13 .
docker compose -f docker-compose.0.7.yml build
```

The 0.7 images each have their own Dockerfile in `docker/` and start from the torch 2.13 base.
They share its CUDA, Python and PyTorch layers (about 8.7 GB on disk), so a server that runs
DiffusionGemma 0.7, Laya and Verdict stores about 21 GB in total.

vLLM listens only inside the container.
Set `OPENJEV_UPSTREAM` to use a vLLM server that you already run.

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

### Performance

A read prefills the whole prompt, so the state length is the main cost. Measured with
[`scripts/bench.py`](scripts/bench.py) on OpenJev 0.6.0 and an RTX PRO 6000 Blackwell, in codiv's
production setup: this image's defaults plus
`OPENJEV_VLLM_ARGS="--kv-cache-memory-bytes 45097156608"`, a fixed 42 GiB KV cache. Each request
asks the three questions of the [example](#try-it) with automatic re-reads on, and its state starts
with a random nonce, so no request reuses another's prefill: every read is a full prefill, the
worst case. A request is billed its state plus about 150 tokens. codiv.ai's light production
traffic (about 2 req/s) ran at the same time.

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

### Apple silicon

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

### Small encoder models

OpenJev also serves two small System One models that other people built and trained. The
credit is theirs. OpenJev only puts them behind the same API. Each is a bidirectional encoder
with a classification head, not a diffusion model. It reads each question in one forward pass,
so an answer is still a distribution over your options.

- **`laya-1.0`**: [Laya](https://github.com/NandhaKishorM/laya) by Nandakishor M /
  [Convai Innovations](https://huggingface.co/convaiinnovations), the
  [laya-typed-decisions](https://huggingface.co/convaiinnovations/laya-typed-decisions)
  checkpoint: ModernBERT-large, fine-tuned on the typed-decisions workflows. Its options share 256
  tokens, so with many options each option is cut to a few tokens. Use about 20 at most, or split
  the question.
- **`verdict-1.4`**: [Verdict](https://github.com/Heman10x-NGU/Verdict-open-jev) by
  [Heman10x](https://huggingface.co/heman10x), the
  [rlcd-modernbert-151m](https://huggingface.co/heman10x/rlcd-modernbert-151m) checkpoint with
  Verdict's v1.4 inference engine: ModernBERT-base with a GLiClass head, calibrated per option
  count.

Each model runs in its own container (`OPENJEV_BACKEND=laya` or `verdict`).
`docker compose -f docker-compose.0.7.yml up -d` starts both next to the vLLM container on the same GPU. The `openjev`
container sends their requests to them (`OPENJEV_MODEL_ROUTES`), so `:8080` serves all three
models. `/v1/models` lists a routed model even when its container is stopped. A request for it
then gets a 503. On a GPU both models use bf16 weights and need about 3.7 GB together. Set
`OPENJEV_GPU_UTIL` to keep that memory free.

Measured on an RTX PRO 6000 with 16 questions per request. GPU memory is the `nvidia-smi` value,
CUDA context included. A short state is about 50 tokens. A full state fills the model's limit.

| Model | GPU memory | 16 questions, short state | 16 questions, full state |
|---|---:|---:|---:|
| `laya-1.0` | 2.5 GB | 10 ms | 109 ms (16 × 1,024 tokens) |
| `verdict-1.4` | 1.2 GB | 7 ms | 21 ms (16 × 512 tokens) |

FlashAttention 2 gave no improvement. Memory was the same, speed was within 6%, and short
states were slower.

To run one model alone, on a GPU or on the CPU:

```bash
docker build -f docker/Dockerfile.laya -t openjev-laya .   # after the base, as above
docker run -d --gpus all -p 127.0.0.1:8081:8080 \
  -v ~/.cache/huggingface:/root/.cache/huggingface openjev-laya
# or without Docker:
pip install -e '.[laya]' && OPENJEV_BACKEND=laya python -m openjev
```

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_LAYA_MODEL` | `convaiinnovations/laya-typed-decisions` | Laya weights: a local directory or a Hugging Face id |
| `OPENJEV_VERDICT_MODEL` | `heman10x/rlcd-modernbert-151m` | Verdict weights: a local directory or a Hugging Face id |
| `OPENJEV_DEVICE` | unset | `cuda` or `cpu` (for `clm`, the heads; for [d1](#d1), one or two GPUs). Unset uses CUDA when a GPU is present |
| `OPENJEV_ENCODER_BATCH` | `16` | the most questions in one forward pass. A larger request uses more passes. |

[How the other models differ](#how-the-other-models-differ) covers their limits and billing. Also:

- Verdict adds an "insufficient evidence" option to each question. OpenJev removes it and scales
  the other probabilities to a sum of 1, as Jev's answer shapes require. Verdict also ignores a
  noul's `criteria`.
- Laya rounds each probability to 4 decimal places.
- On a GPU the weights are bf16, not fp32. On 36 test answers per model, no top option changed.
  Probabilities moved by at most 0.021 (Laya) and 0.007 (Verdict).
- The Verdict prompt format and temperatures come from Verdict's inference engine (v1.4). For
  the same input, the probabilities are the same as that engine's output.

For benchmarks, training, fine-tuning and known limits, read the authors' repositories:
[Laya](https://github.com/NandhaKishorM/laya) and
[Verdict](https://github.com/Heman10x-NGU/Verdict-open-jev). The `laya` container runs Laya's
[`laya`](https://pypi.org/project/laya/) package. Verdict uses
[ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base) (Answer.AI, LightOn) and
[GLiClass](https://github.com/Knowledgator/GLiClass) (Knowledgator).

### CLM

[CLM](https://github.com/Contrastive-LM/CLM) (Contrastive Language Model) is Contrastive-LM's
model; the credit is theirs. The [CLM-v0.1-8B](https://huggingface.co/Contrastive-LM/CLM-v0.1-8B)
checkpoint is two small heads (a state head and an action head, 9.4M parameters each) on top of a
frozen [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). Qwen3-8B turns the state (with the
question appended) and each option into its last-token embedding. The heads project them to 512
dimensions, and an answer is the softmax over the scaled cosine of each option with the state.

The `clm` image (`docker/Dockerfile.clm`) runs vLLM's pooling runner for Qwen3-8B and the heads
in one container, on the vLLM commit in [Caveats](#caveats). The prompt layout, the heads and
the scoring come from Contrastive-LM's [`contrastive-lm`](https://pypi.org/project/contrastive-lm/)
package (0.1.0).

```bash
docker build -f docker/Dockerfile.clm -t openjev-clm .   # after the base, as above
docker run -d --gpus all --ipc host -p 127.0.0.1:8083:8080 \
  -v ~/.cache/huggingface:/root/.cache/huggingface openjev-clm
```

Next to DiffusionGemma, run `docker compose -f docker-compose.0.7.yml --profile clm up -d` and add
`clm-v0.1=http://clm:8080` to `OPENJEV_MODEL_ROUTES`. CLM runs its own vLLM, so lower the
`openjev` service's `OPENJEV_GPU_UTIL` to leave it room; `OPENJEV_CLM_GPU_UTIL` (default 0.12) is its
share of the GPU.

The default weights are [Qwen/Qwen3-8B-FP8](https://huggingface.co/Qwen/Qwen3-8B-FP8). On an
RTX 3090 (Ampere, no FP8 compute) vLLM runs them as weight-only FP8 through Marlin. On 581
four-way SQuAD questions, FP8 and bf16 agreed on 98.5% of top options. The mean embedding cosine
was 0.9992 and accuracy went from 89.7% to 88.8%.
[RedHatAI/Qwen3-8B-FP8-dynamic](https://huggingface.co/RedHatAI/Qwen3-8B-FP8-dynamic) does not
start on Ampere with this vLLM. Set `OPENJEV_MODEL=Qwen/Qwen3-8B` for bf16.

Measured on one RTX 3090 at `OPENJEV_GPU_UTIL=0.85`. Each request has a unique state (a SQuAD
paragraph) and 3 questions, about 550 prompt tokens in all:

| Weights | Weights in GPU memory | KV / prefix cache | 1 request at a time | 64 at a time |
|---|---:|---:|---:|---:|
| Qwen3-8B-FP8 | 7.7 GB | 78k tokens | 99 ms | 18 req/s, 9.6k prompt tokens/s |
| Qwen3-8B (bf16) | 14.1 GB | 33k tokens | 130 ms | 18 req/s, 9.8k prompt tokens/s |

The GPU is the limit: prefill is compute-bound, and weight-only FP8 does not add compute on Ampere.
What FP8 buys there is latency at low load and 2.4 times the prefix cache.
`--max-num-batched-tokens 8192` gave no gain.

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_CLM_HEAD` | `Contrastive-LM/CLM-v0.1-8B` | the heads, a Hugging Face repo holding `CLM_v0.1-8B.pt` or a local `.pt` file |
| `OPENJEV_CLM_MAX_TOKENS` | `2048` | longest text sent to Qwen3-8B. A longer one loses its start. |
| `OPENJEV_CLM_WORKERS` | `32` | requests read at once, so that vLLM batches them |
| `OPENJEV_CLM_CACHE` | `256MiB` | GPU memory for cached projections, a size or a fraction of the GPU. `0` turns it off. |
| `OPENJEV_CLM_EMBED_CACHE` | `20000` | embeddings kept in host memory (16 KB each) |

Score questions can ignore the state. Upstream reports one level winning whatever the state
says ([CLM issue #3](https://github.com/Contrastive-LM/CLM/issues/3)), and in our checks a
thankful customer scored "annoyed". Choice and noul questions follow the state. Evaluate score
questions on your own data before you rely on them.

### JevK5

[JevK5](https://github.com/allebee/jevk5) is Alibi Serikbay's model; the credit is theirs. The
[JevK5](https://huggingface.co/alibiserikbay/JevK5) checkpoint (v0.3) is Qwen3.5-4B with a LoRA
distilled from Qwen3.6-27B and GPT-6 Luna, merged. Each question becomes a JSON prompt with its
options lettered A to P, and the answer is a softmax over those letters' next-token logits under
one calibration temperature (1.22, from the checkpoint's `jevk5_config.json`). The readout is
[SemIf's](https://github.com/TheoLeeCJ/SemIf). A question with more than 16 options takes several
passes, combined as JevK5 combines them, with the knockout's own temperature from the same file
(0.93).

The `jevk5` image (`docker/Dockerfile.jevk5`) runs the checkpoint in bf16 on vLLM (the commit in
[Caveats](#caveats)) and asks it for the letters' logprobs. The prompt
and the combining of passes come from JevK5's own [`jevk5`](https://github.com/allebee/jevk5)
package (0.3.3). JevK5's own server reads one question at a time; here vLLM batches the questions
of all requests together.

```bash
docker build -f docker/Dockerfile.jevk5 -t openjev-jevk5 .   # after the base, as above
docker run -d --gpus all --ipc host -p 127.0.0.1:8084:8080 \
  -v ~/.cache/huggingface:/root/.cache/huggingface openjev-jevk5
```

Next to DiffusionGemma, run `docker compose -f docker-compose.0.7.yml --profile jevk5 up -d` and add
`jevk5-0.3=http://jevk5:8080` to `OPENJEV_MODEL_ROUTES`, as for CLM. `OPENJEV_JEVK5_GPU_UTIL`
(default 0.12) is its share of the GPU.

On JevBench's 231 public items, OpenJev and JevK5's own published v0.3 run gave the same input
token count on all 231, so the prompts are identical, and the same top answer on 230. The other
is an exact 50/50 tie, broken the other way. Probabilities differed by 0.0002 at the median and
0.027 at most (vLLM's kernels are not transformers'). OpenJev scored 87.4%, JevK5's run 87.9%
(the tie). None of these items has more than 16 options.

Measured on one RTX 3090 at `OPENJEV_GPU_UTIL=0.85` (7.9 GB of weights, 284k KV tokens), with the
same requests as for CLM:

| Request | 1 at a time | 32–64 at a time |
|---|---:|---:|
| 3 questions (a 4-way choice, a noul, a 3-level score), about 700 prompt tokens | 116 ms | 8–11 req/s, 8k prompt tokens/s |
| one 10-way choice | 75 ms | 20 req/s |

The GPU is the limit (100% busy at its 350 W cap). `--max-num-batched-tokens 8192` gave no gain.
Qwen3.5's linear-attention layers make vLLM cache prompts in blocks of 528 tokens, so questions
about a state shorter than that do not share its prefill; longer states do.

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_JEVK5_WORKERS` | `32` | reads in flight to vLLM at once |

The image sets `VLLM_USE_FLASHINFER_SAMPLER=0`. A read takes one greedy token and keeps only
logprobs, and FlashInfer's sampler would need a CUDA compiler the image does not have.

### Clef

[Clef and Clef-flash](https://blog.cloudflare.com/clef-decision-models) are Cloudflare's models;
the credit is theirs. [Clef](https://huggingface.co/Cloudflare/clef) is Qwen3.8-27B and
[Clef-flash](https://huggingface.co/Cloudflare/clef-flash) is Qwen3.5-9B, each with its vision
encoder and a small transformer head over the final hidden states. The head scores every option of every question
in one forward pass, so the questions of a request are read together and the state is read
once. The prompt layout and the head are Cloudflare's own `joint_schema_model.py`, which ships
with the weights.

OpenJev serves two community quantizations, NVFP4 with FP8 where it matters most. They need a
Blackwell GPU, and keep the vision encoder and `lm_head` (which the head reads) in bf16:

| Model | Checkpoint | Size | Against the bf16 release |
|---|---|---|---|
| `clef-1.0` | [simonlehmann/clef-NVFP4](https://huggingface.co/simonlehmann/clef-NVFP4) | 23 GB | the same top answer on 98.5% of BANKING77 and 96.9% of questions about photos |
| `clef-flash-1.0` | [alpha-x-ai/clef-flash-NVFP4](https://huggingface.co/alpha-x-ai/clef-flash-NVFP4) | 10.3 GB | the same top answer on 98.9% of 1,358 questions, 99.3% of those about photos |

Those are their authors' numbers. Measure on your own data. On 8 text and image cases (17
questions) OpenJev gave the same top answer as each checkpoint's own `clef_vllm.py` on all 17,
with the same token counts, and probabilities within 0.03.

Measured on one RTX PRO 6000 (Blackwell):

| Model | Weights | 3 questions, 319 tokens, 1 at a time | the same with a receipt image | 32 at a time |
|---|---:|---:|---:|---:|
| `clef-flash-1.0` | 9.7 GiB | 27 ms | 35 ms | 116 req/s |
| `clef-1.0` | 22.7 GiB | 46 ms | 92 ms | 42 req/s |

The backbone runs on vLLM inside the API server, with the head in vLLM's pooler
(`openjev/clef_vllm.py`, from [kurcontko's plugin](https://huggingface.co/kurcontko/clef-NVFP4)).
The head needs each request's question and option spans, which vLLM's HTTP pooling API cannot
carry. vLLM batches concurrent requests. Images go before the state, as Clef was trained.

The `clef` image (`docker/Dockerfile.clef`) has the vLLM commit of DiffusionGemma's 0.7.0 image
(`a3e0243b`), without its DiffusionGemma patches, so Clef can move to a newer vLLM on its own. It serves Clef-flash by
default; `OPENJEV_BACKEND=clef` serves the 27B.

```bash
docker build -f docker/Dockerfile.clef -t openjev-clef .   # after the base, as above
docker run -d --gpus all --ipc host -p 127.0.0.1:8085:8080 \
  -v ~/.cache/huggingface:/root/.cache/huggingface openjev-clef
```

Next to DiffusionGemma, run `docker compose -f docker-compose.0.7.yml --profile clef up -d` and add
`clef-flash-1.0=http://clef:8080` to `OPENJEV_MODEL_ROUTES`. `OPENJEV_CLEF_GPU_UTIL` (default 0.15)
is its share of the GPU; `OPENJEV_CLEF_BACKEND=clef` serves the 27B instead.

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_CLEF_MODEL` | `simonlehmann/clef-NVFP4` or `alpha-x-ai/clef-flash-NVFP4` | the weights: a Hugging Face repo or a local directory with Clef's head and `joint_schema_model.py` |
| `OPENJEV_CLEF_MAX_TOKENS` | `16384` | longest read, images and questions included |
| `OPENJEV_GPU_UTIL` | `0.85` | vLLM's `gpu_memory_utilization` |
| `OPENJEV_MAX_NUM_SEQS` | `64` | requests vLLM reads at once |

### How the other models differ

Laya, Verdict, CLM and JevK5 take text only: `images`, `steps` above 1, `samples` above 1,
`think` and `sequential` get a 400. Clef takes images; the rest get a 400.

| Model | Longest read | A longer state | `usage.input_tokens` counts |
|---|---|---|---|
| `laya-1.0` | 1,024 tokens, options included | is cut, with no error | what the model read. Each question reads the state again |
| `verdict-1.4` | 512 tokens, options included | is cut, with no error | what the model read. Each question reads the state again |
| `clm-v0.1` | 2,048 tokens | loses its start, so the question (which comes last) survives. Upstream CLM cuts the end ([CLM PR #6](https://github.com/Contrastive-LM/CLM/pull/6)) | only the texts it had to embed, so a repeated request reports 0 |
| `jevk5-0.3` | 16,384 tokens | gets a 400, never a cut | every pass, as JevK5 does. Each question reads the state again |
| `clef-1.0`, `clef-flash-1.0` | 16,384 tokens, images and questions included | loses its end, as Cloudflare's code cuts it, with no error. Questions or images that fill the window alone get a 400 | the one read, images included |

### Settings

The server reads its settings from the environment. The settings for one backend only are in
that backend's section: [Apple silicon](#apple-silicon), [Small encoder models](#small-encoder-models),
[CLM](#clm), [JevK5](#jevk5) and [Clef](#clef).

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_BACKEND` | `vllm` (each image sets its own) | `decider` for [OpenJev 1.0](#openjev-10), `d1` (or `d1-2b`) for d1-2B, `d1-3b` for d1-3B; `diffusiongemma` (or `vllm`) for DiffusionGemma on vLLM, `mlx` to run it in-process on Apple silicon. `laya` or `verdict` for a [small encoder model](#small-encoder-models), `clm` for [CLM](#clm), `jevk5` for [JevK5](#jevk5), `clef` or `clef-flash` for [Clef](#clef) |
| `OPENJEV_MODEL_ROUTES` | unset | `name=url,...`: other OpenJev servers. A request for one of these model names goes to that server unchanged. |
| `OPENJEV_FORWARD_TIMEOUT` | `300` | seconds before a request forwarded to another OpenJev server is a 503 |
| `OPENJEV_UPSTREAM` | unset | external vLLM server URL. When set, the container does not start its own |
| `OPENJEV_MODEL` | `nvidia/diffusiongemma-26B-A4B-it-NVFP4` | weights for the built-in vLLM. `Qwen/Qwen3-8B-FP8` for `clm`, `alibiserikbay/JevK5` for `jevk5` |
| `OPENJEV_GPU_UTIL` | `0.9` | vLLM `--gpu-memory-utilization`. `0.85` for `clm` and `jevk5` |
| `OPENJEV_MAX_NUM_SEQS` | `64` | vLLM `--max-num-seqs` |
| `OPENJEV_MAX_MODEL_LEN` | `65536` | vLLM `--max-model-len`. `2048` for `clm`, `16384` for `jevk5` |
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

## Caveats

- The vLLM image (vLLM 0.34, and DiffusionGemma's 0.7.0 image at an October 2026 commit) makes
  two changes to vLLM for DiffusionGemma. A build fails if either change no longer applies.
  - It raises the limit of exact label ids per request from 128 to 512, for choices of up to
    255 options.
  - `docker/patches/vision_prefix_lm.py` gives image tokens bidirectional attention, as the
    checkpoint config asks. Upstream vLLM does this for Gemma4 but not yet for DiffusionGemma.
- The `clm` and `jevk5` images still pin 0.5's vLLM commit (`1b3b88ec`), with neither change.
- Answer quality is the quality of DiffusionGemma 26B-A4B in this mode. Evaluate it on your own
  tasks before you rely on it.

## Development

```bash
pip install -e '.[test]' && pytest
OPENJEV_LIVE_URL=http://127.0.0.1:8080 pytest tests/test_live.py   # end to end against a running server
OPENJEV_MLX_TEST_MODEL=path/to/weights pytest tests/test_mlx_model.py   # MLX against the real model
```

Run the live checks after you build an image and before a cutover. They cover each read
option, images, chat, and the encoder models that the server lists.

## License

Apache-2.0. pplx-decider-v1.3 (Perplexity) is Apache-2.0; OpenJev runs its own protocol code
from the checkpoint. d1-2B and d1-3B (Liquid AI) are under the
[LFM Open License v1.0](https://huggingface.co/LiquidAI/d1-2B/blob/main/LICENSE), which allows
commercial use by organizations under $10M of annual revenue. The DiffusionGemma weights are Apache-2.0 (NVIDIA / Google). Laya
(Nandakishor M / Convai Innovations) and Verdict (Heman10x) are Apache-2.0, weights and code.
`openjev/encoders.py` adapts Verdict's prompt format and calibration from its repository.
