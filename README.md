# OpenJev

**Fast, calibrated, typed decisions from open models.** OpenJev is an open-source "System One"
decision server. Send it a state (text, and images if you like) and typed questions: yes/no,
choice or score. For each question it returns a probability for every option and a confidence,
in milliseconds to a fraction of a second. OpenJev reads the answers from the model's own
probabilities and never generates text, so an answer cannot go off-schema.

It speaks TypeSafe's [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) wire
API (`/v1/systemone`), so the Jev SDKs work with it unchanged, and OpenAI's
[Decisions API](https://developers.openai.com/api/docs/guides/decisions) (`/v1/decisions`).

> **Free public instance:** [Codiv](https://codiv.ai) is a free, non-commercial, public-benefit
> instance of OpenJev. There are no paid plans. Endpoint: `https://api.codiv.ai/v1/systemone`

OpenJev is an independent project. It is not affiliated with or endorsed by TypeSafe AI.

## Models

OpenJev 1.0's two top models are Perplexity's pplx-decider-v1.3, the default (`openjev-latest`),
and Google's DiffusionGemma:

| Model id | Model | Size | Reads | GPU memory |
|---|---|---|---|---|
| `pplx-decider-v1.3` | [pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) by Perplexity | 27B | text and images, 32,768 tokens | one 24 GB GPU (int4), two (int8) or one 96 GB GPU (FP8) |
| `diffusiongemma-26b` | [DiffusionGemma 26B-A4B](https://huggingface.co/google/diffusiongemma-26B-A4B-it) by Google, [NVFP4 weights](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4) | 26B, 4B active | text and images, 65,536 tokens; also writes text | one 24 GB GPU (32,768 tokens) or two; or a Mac with MLX |

It also runs these:

| Model id | Model | Size | Reads | GPU memory |
|---|---|---|---|---|
| `d1-2b` | [d1-2B](https://huggingface.co/LiquidAI/d1-2B) by Liquid AI | 1.9B | text and images, 8,192 tokens | 5.4 GB, or 2.8 GB on each of two GPUs |
| `d1-3b` | [d1-3B](https://huggingface.co/LiquidAI/d1-3B) by Liquid AI | 3.1B | text and images, 32,768 tokens | 9.2 GB |
| `clef-1.0` | [Clef](https://huggingface.co/Cloudflare/clef) by Cloudflare, NVFP4 | 27B | text and images, 16,384 tokens | a Blackwell GPU, 23 GB of weights |
| `clef-flash-1.0` | [Clef-flash](https://huggingface.co/Cloudflare/clef-flash) by Cloudflare, NVFP4 | 9B | text and images, 16,384 tokens | a Blackwell GPU, 10 GB of weights |
| `jevk5-0.3` | [JevK5](https://github.com/allebee/jevk5) by Alibi Serikbay | 4B | text, 16,384 tokens | one 24 GB GPU |
| `clm-v0.1` | [CLM](https://github.com/Contrastive-LM/CLM) by Contrastive-LM | 8B | text, 2,048 tokens | one 24 GB GPU |
| `laya-1.0` | [Laya](https://github.com/NandhaKishorM/laya) by Nandakishor M / Convai Innovations | 421M | text, 1,024 tokens | 2.5 GB, or the CPU |
| `verdict-1.4` | [Verdict](https://github.com/Heman10x-NGU/Verdict-open-jev) by Heman10x | 151M | text, 512 tokens | 1.2 GB, or the CPU |

d1 runs from OpenJev 1.0's images; Clef, JevK5, CLM, Laya and Verdict from OpenJev 0.7's
([details](docs/other-models.md)).

A choice can have up to 255 options (Verdict: 24), a score up to 10 levels.

## Accuracy

Measured independently by the [Jev Decision Index](https://huggingface.co/spaces/multimodalart/jev-decision-index)
(as of 2026-11-21), which runs every open System One model on about 110,000 requests: 37 public
benchmarks in five areas (knowledge, language, retrieval, tools, arts), chance-corrected so that
0 is random guessing and 100 is perfect. Its ranking, the Full score, comes from private tests
that nobody can train on. JevBench public is [JevBench](https://github.com/fstandhartinger/jevbench)'s
231 published questions, measured by us.

| Model | Decision Index Full score | Public benchmarks | Accuracy | Calibration error (ECE) | JevBench public |
|---|---:|---:|---:|---:|---:|
| **`pplx-decider-v1.3`** | **67.7** | **69.7** | **80.3%** | 0.042 | **90.5%** |
| `diffusiongemma-26b` | 37.6 | 37.8 | 62.1% | 0.232 | 81.4% |
| `clef-1.0` | 54.9 | 61.7 | 77.8% | 0.040 | |
| `clef-flash-1.0` | 44.4 | 56.2 | 75.6% | 0.025 | |
| `jevk5-0.3` | 36.6 | 41.1 | 65.7% | 0.061 | 87.4% |
| `d1-2b` | 34.4 | 51.1 | 71.9% | **0.012** | 76.6% |
| `d1-3b` | 31.1 | 49.0 | 70.2% | 0.047 | 74.9% |
| `laya-1.0` | 9.2 | 6.2 | 37.7% | 0.140 | |
| `clm-v0.1` | 6.5 | 7.4 | 35.8% | 0.323 | |
| `verdict-1.4` | 2.0 | 1.9 | 36.9% | 0.154 | |
| *Jev 1.14 (TypeSafe, for reference)* | *60.2* | *60.7* | *74.3%* | *0.080* | |

`pplx-decider-v1.3` ranks 34th of the 345 systems on the Decision Index, above Jev 1.14. The Index
measured each model's own release; the DiffusionGemma row is OpenJev's own server. OpenJev's
quantized checkpoints agree with the releases on 97.7% to 99.3% of top answers (the default int4
one on a 24 GB GPU 97.7%, against 98.4% for the bf16 release in the same mode), and the JevBench
column is measured on them (`pplx-decider-v1.3`: the 2x RTX 3090 int8 checkpoint).
[docs/pplx-decider.md](docs/pplx-decider.md#accuracy) has the agreement measurements.

## Speed

OpenJev is a server, so speed is measured as one: each cell gives the median latency with one
request at a time, then the requests per second with 16 at a time. Every request asks 3
JevBench questions about a state of the length shown; the image is 1,600 × 1,000 pixels. One
model on the GPUs at a time, from its released image, measured 2026-12-01. A blank cell is past
the model's limit (d1-2B reads 8k tokens; JevK5, CLM, Laya and Verdict take no images) or was not
measured. [docs/speed.md](docs/speed.md) has the p95s, the token counts and the method.

**One RTX PRO 6000 Blackwell (96 GB)**

| Model | 100 tokens | 1k tokens | 4k tokens | 16k tokens | 1k tokens + image |
|---|---:|---:|---:|---:|---:|
| `pplx-decider-v1.3` | 64 ms · 17/s | 194 ms · 5.2/s | 621 ms · 1.4/s | 2.9 s · 0.3/s | 432 ms · 2.1/s |
| `diffusiongemma-26b` | 87 ms · 38/s | 111 ms · 21/s | 220 ms · 7.0/s | 803 ms · 1.5/s | 141 ms · 16/s |
| `d1-2b` | 10 ms · 177/s | 20 ms · 63/s | 52 ms · 20/s |  | 92 ms · 21/s |
| `d1-3b` | 11 ms · 96/s | 26 ms · 40/s | 80 ms · 13/s | 336 ms · 3.1/s | 146 ms · 10/s |
| `clef-1.0` | 65 ms · 23/s | 119 ms · 9.1/s | 368 ms · 2.9/s |  | 263 ms · 4.2/s |
| `clef-flash-1.0` | 29 ms · 72/s | 44 ms · 29/s | 125 ms · 9.0/s |  | 104 ms · 14/s |
| `jevk5-0.3` | 43 ms · 47/s | 72 ms · 16/s | 163 ms · 6.0/s |  |  |
| `clm-v0.1` | 17 ms · 151/s | 48 ms · 29/s |  |  |  |
| `laya-1.0` | 11 ms · 98/s | 22 ms · 49/s |  |  |  |
| `verdict-1.4` | 7 ms · 153/s | 9 ms · 133/s |  |  |  |

**Two RTX 3090 (24 GB each, NVLink)**: `pplx-decider-v1.3`, DiffusionGemma and d1-2B over both GPUs,
the others on one. DiffusionGemma on one RTX 3090 is in [docs/speed.md](docs/speed.md#1x-rtx-3090-diffusiongemma).
Clef's NVFP4 checkpoints need Blackwell.

| Model | 100 tokens | 1k tokens | 4k tokens | 16k tokens | 1k tokens + image |
|---|---:|---:|---:|---:|---:|
| `pplx-decider-v1.3` | 114 ms · 11/s | 323 ms · 3.1/s | 1.1 s · 0.9/s | 5.0 s · 0.2/s | 764 ms · 1.4/s |
| `diffusiongemma-26b` | 128 ms · 18/s | 218 ms · 7.6/s | 512 ms · 2.4/s | 2.1 s · 0.5/s | 271 ms · 6.4/s |
| `d1-2b` | 21 ms · 64/s | 48 ms · 23/s | 144 ms · 7.3/s |  | 197 ms · 7.2/s |
| `d1-3b` | 25 ms · 40/s | 68 ms · 15/s | 222 ms · 4.8/s | 882 ms · 1.2/s | 341 ms · 3.7/s |
| `jevk5-0.3` | 94 ms · 16/s | 199 ms · 5.5/s | 486 ms · 1.9/s |  |  |
| `clm-v0.1` | 59 ms · 34/s | 196 ms · 5.8/s |  |  |  |
| `laya-1.0` | 19 ms · 55/s | 62 ms · 16/s |  |  |  |
| `verdict-1.4` | 13 ms · 84/s | 17 ms · 64/s |  |  |  |

## How OpenJev reads an answer

Every model answers the same way: one forward pass that never writes text. The server gives
the model a prompt with an answer position for each question, reads the probability the model
puts on each option there, and returns that distribution. `confidence` is `1 − H(p)/ln K`: 1
when the model is certain, 0 when every option is equally likely. How each model is read:

- **`pplx-decider-v1.3`**: pplx-decider-v1.3 is Qwen3.8-27B whose full-attention layers see the whole
  sequence, not only what comes before. Each question ends in a marker token, and a readout head
  scores up to 255 options from the hidden state there, with Perplexity's calibrated temperature.
  The state is read once for all of a request's questions, as Perplexity trained it. Prompts come
  from the checkpoint's own protocol code.
- **`diffusiongemma-26b`**: DiffusionGemma is a diffusion model. OpenJev masks one token per question in
  its canvas and reads the label tokens' probabilities in one read-only pass, reading again
  when an answer is uncertain ([how](docs/diffusiongemma.md#how-it-reads)).
- **`d1-2b`, `d1-3b`**: Liquid AI's code, which ships with the weights, reads all of a request's
  questions in one pass ("set" attention) and scores each question's options at its answer slot.
- **`clef-1.0`, `clef-flash-1.0`**: Cloudflare's joint schema head scores every option of every
  question from the final hidden states, in one pass.
- **`jevk5-0.3`**: the options are lettered A to P, and the answer is a softmax over the letters'
  next-token logits, with JevK5's calibration temperature.
- **`clm-v0.1`**: two heads turn the state (with the question) and each option into embeddings;
  the answer is a softmax over their scaled cosine similarities.
- **`laya-1.0`, `verdict-1.4`**: bidirectional encoders with classification heads (Verdict's
  is GLiClass), one forward pass per question.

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

## APIs

| Endpoint | API |
|---|---|
| `POST /v1/systemone` | Jev's System One API: `{model, state, questions, images}` → `{model, answers, usage}`. The Jev SDKs work unchanged; `jev-latest` and `jev-preview` mean `openjev-latest` |
| `POST /v1/decisions` | OpenAI's Decisions API: `{model, input, questions: [...]}` → `{model, answers: [...], usage}`, so the OpenAI SDKs' `client.decisions.create` works |
| `POST /v1/chat/completions` | OpenAI-style text generation, with DiffusionGemma (`diffusiongemma-26b`) only |
| `GET /v1/models` | the models a server runs |

Question types: **`noul`** (yes/no) returns `P(yes)`; **`choice`** takes `criteria:
{option: description}` and returns the probabilities, the top option and a confidence;
**`score`** takes up to 10 levels and returns their probabilities and the expected level.
Images are inline `data:` URLs, up to 8 a request. Errors keep Jev's shapes (OpenAI's on
`/v1/decisions`).

```bash
curl https://api.codiv.ai/v1/systemone \
  -H "Authorization: Bearer $TYPESAFE_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "openjev-latest", "state": "I was charged twice this month.",
       "questions": {"is_billing": {"type": "noul", "instructions": "Is this a billing issue?"}}}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.codiv.ai/v1", api_key="sk-codiv-...")
d = client.decisions.create(
    model="openjev-latest",
    input="I was charged twice this month.",
    questions=[{"type": "predicate", "name": "is_billing", "instructions": "Is this a billing issue?"}],
)
d.answers[0].probability  # P(yes)
```

[docs/api.md](docs/api.md) has every field, error and option.

## Run it

Each model runs in its own container on the GPU you give it, behind one address. Say which models
and which GPUs in a `.env` file, then start them:

```bash
git clone https://github.com/razorback16/openjev && cd openjev
cat > .env <<'END'
COMPOSE_PROFILES=decider,diffusiongemma
DECIDER_GPU=0
DIFFUSIONGEMMA_GPU=1
END
docker compose up -d
curl localhost:8080/v1/models
```

| GPUs | `.env` |
|---|---|
| 2x RTX 3090 or 4090 (24 GB) | `COMPOSE_PROFILES=decider,diffusiongemma`, `DECIDER_GPU=0`, `DIFFUSIONGEMMA_GPU=1` |
| 1x RTX PRO 6000 Blackwell (96 GB) | `COMPOSE_PROFILES=decider,diffusiongemma`, both on GPU 0 (the default); add `d1` for d1-2B beside them |
| 1x RTX 3090 or 4090 (24 GB) | one model: `COMPOSE_PROFILES=decider` or `COMPOSE_PROFILES=diffusiongemma` |

The profiles are `decider` (pplx-decider-v1.3), `diffusiongemma` (diffusiongemma-26b, text
generation too), `d1` (d1-2B, or d1-3B with `OPENJEV_D1=d1-3b`), and OpenJev 0.7's `laya`, `verdict`,
`clm`, `jevk5` and `clef` ([d1](docs/d1.md), [the others](docs/other-models.md)). Each model's GPU
is `<PROFILE>_GPU`, as `nvidia-smi` numbers them (default 0).

- The `gateway` container always runs and holds `127.0.0.1:8080`. It finds which models are up and
  passes each request to the container serving its model; `/v1/models` lists them, and
  `openjev-latest` names pplx-decider-v1.3 when it runs (`OPENJEV_DEFAULT_MODEL` picks another).
- Each model takes its settings from its GPU when it starts. On a 24 GB GPU it takes the whole GPU:
  pplx-decider-v1.3 as the int4 checkpoint and DiffusionGemma at 32,768 tokens. On a 96 GB GPU each
  takes a fixed share, so both fit with d1 beside them: pplx-decider-v1.3 as the FP8 checkpoint in
  half, DiffusionGemma at 65,536 tokens in 0.35. A model that doesn't fit the memory free on its
  GPU stops with a message that names the GPU and what to change. Models that share a GPU start
  one at a time. [docs/settings.md](docs/settings.md#hosting) has the details.
- Any setting can be overridden per model in `docker-compose.override.yml`, which compose reads too.

The int4 checkpoint downloads from [Hugging Face](https://huggingface.co/razorback16/pplx-decider-v1.3-W4A16-GPTQ)
on first start; the FP8 one you make once with [`scripts/decider`](scripts/decider/README.md). A model
can also run alone with `docker run`, for example pplx-decider-v1.3 in int8 over two 24 GB GPUs, twice
as fast as int4 on one ([settings](docs/pplx-decider.md)), or DiffusionGemma over two
([settings](docs/diffusiongemma.md#nvidia-gpu)).

## Documentation

- [pplx-decider-v1.3](docs/pplx-decider.md): images, quantizations, question layout, accuracy
  against Perplexity's runtime, settings.
- [d1-2B and d1-3B](docs/d1.md): memory, warm-up, settings.
- [DiffusionGemma](docs/diffusiongemma.md): how it reads, NVIDIA GPUs (one or two 24 GB GPUs
  included), Apple silicon, performance.
- [Other models](docs/other-models.md): Laya, Verdict, CLM, JevK5 and Clef.
- [Speed](docs/speed.md): both setups in detail, and how to measure your own.
- [API reference](docs/api.md): fields, extensions, errors and the Decisions API mapping.
- [Settings](docs/settings.md): the environment variables every backend shares.
- [CHANGELOG.md](CHANGELOG.md)

## Development

```bash
pip install -e '.[test]' && pytest
OPENJEV_LIVE_URL=http://127.0.0.1:8080 pytest tests/test_live.py   # end to end against a running server
```

## License

Apache-2.0. The models are their makers', under their own licenses: pplx-decider-v1.3
(Perplexity) is Apache-2.0, and OpenJev runs its own protocol code from the checkpoint. d1-2B
and d1-3B (Liquid AI) are under the
[LFM Open License v1.0](https://huggingface.co/LiquidAI/d1-2B/blob/main/LICENSE), which allows
commercial use by organizations under $10M of annual revenue. DiffusionGemma (Google) is
Apache-2.0. Laya (Nandakishor M / Convai Innovations) and Verdict (Heman10x)
are Apache-2.0, weights and code; `openjev/encoders.py` adapts Verdict's prompt format and
calibration from its repository. See the Clef, CLM and JevK5 pages for theirs.
