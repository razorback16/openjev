# API reference

## Endpoints

| Endpoint | |
|---|---|
| `POST /v1/systemone` | `{state, model, questions}` → `{model, answers, usage}` |
| `POST /v1/decisions` | OpenAI's [Decisions API](https://developers.openai.com/api/docs/guides/decisions): `{model, input, questions: [...]}` → `{model, answers: [...], usage}` ([below](#openai-decisions-api)) |
| `POST /v1/chat/completions` | OpenAI-style text generation with model `diffusiongemma-26b`, on a server that runs DiffusionGemma ([below](#text-generation)) |
| `GET /v1/models` | the models the server runs, routed ones included (`OPENJEV_MODEL_ROUTES`) |
| `GET /health` | `{"status": "ok"}`, or 503 `{"status": "engine_dead"}` when the model's engine has died. `?routes=1` adds `routes`: each routed model's container's own `/health` status (`ok`, `engine_dead`, `timeout`, `unreachable`) and the milliseconds it took, asked with a 2 s timeout and no read, so a busy GPU doesn't slow it. The status code stays this container's own. Needs no key |

`openjev-latest`, `jev-latest` and `jev-preview` name the server's default model,
`pplx-decider-v1.3`, so the TypeSafe SDKs' defaults work. On a server that runs DiffusionGemma
alone, all three name DiffusionGemma. On one that runs another model alone (d1, Laya, Verdict, CLM,
JevK5 or Clef), `jev-latest` and `jev-preview` name that model, and `openjev-latest` gets `400`
`Unknown model`. The names models had before 1.0, `openjev-1.0` (pplx-decider-v1.3)
and `openjev-0.1` (DiffusionGemma), still work; `/v1/models` lists only the models' own names, and
responses carry them.

## Questions and answers

Question types:

- **`noul`** (yes/no): takes optional `criteria: {true, false}`. Returns `{noul: P(yes)}`.
- **`choice`**: takes `criteria: {name: description}`. Returns
  `{choice, probabilities, confidence}`.
- **`score`**: takes `criteria: [level0, level1, …]` (1–10 levels; a single level is answered
  directly, as for a choice with one option). Returns
  `{score: Σ i·pᵢ, legend, probabilities, confidence}`.

`confidence` is `1 − H(p)/ln K`: 1 when the model is certain, 0 when the distribution is
uniform. `usage.input_tokens` counts prompt tokens, image tokens included.
`usage.output_tokens` is 0 unless you set `think` (DiffusionGemma).

Each response has a `Server-Timing` header:

```
server-timing: model;dur=41.2, server;dur=2.8, total;dur=44.0
```

`model` is the time spent on the model, summed over the request's reads. It can be more than
`total` when reads run in parallel. `server` is the remaining time: schema compile,
tokenization, validation and serialization. Neither includes your network.

## Errors

Errors use the same shapes as Jev, checked against the live API:

- `422` with a FastAPI validation list for a field of the wrong shape.
- `400` with a plain-text reason for a question the server cannot ask (no options, too many
  options, or too many score levels).
- `400` `api_usage_error` for an unknown model or question type.
- `{"detail": {"error_type", "message"}}` for auth errors (`401`/`403`).
- `429` for rate limits. `529` when the server is overloaded.

## Differences from Jev

- Model names are OpenJev's own. `jev-latest` and `jev-preview` are aliases. A pinned Jev
  version such as `jev-1.13.0` gets `400` `Unknown model`.
- pplx-decider-v1.3 and d1 read all of a request's questions at once. DiffusionGemma reads them in
  chunks of about 12 per read, which run in parallel.

## Extensions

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

### Priority

`priority` is an integer, on every model and on `/v1/systemone`, `/v1/decisions` and
`/v1/chat/completions`. Lower is served sooner, and the default is 0, so requests without it are
served first come first served, as before. It orders requests wherever they wait:

- in vLLM, which OpenJev starts with `--scheduling-policy priority` (`OPENJEV_SCHEDULING_POLICY`);
- at OpenJev's own limits in front of vLLM (`OPENJEV_MAX_INFLIGHT`, `OPENJEV_GEN_MAX_INFLIGHT`).

A request already running is never stopped to start a lower-priority one. At the bound on
requests in progress (`OPENJEV_MAX_QUEUE`, or `OPENJEV_GEN_MAX_QUEUE` for generations waiting), a
request with a lower priority than the highest one in progress takes that one's place, and that
one gets the 529. A request whose priority is the highest gets the 529 itself.

The server takes `priority` as given, so a public server should put a proxy in front that sets or
removes it. Codiv's gateway sets it from each user's recent token use: a user who has used little
lately goes first. pplx-decider-v1.3, DiffusionGemma and Clef order by it; the other models accept
it and ignore it.

A client that disconnects before its answer starts also cancels the request, and with it the work
on the GPU.

## OpenAI Decisions API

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

## Text generation

`POST /v1/chat/completions` generates text with DiffusionGemma, OpenAI style, on a server that
runs it (or routes to one). Use model `diffusiongemma-26b`. It supports streaming and tools. The
server ignores sampling fields (`temperature`, `seed`, penalties and similar) because vLLM
refuses them for diffusion models.
`max_tokens` defaults to 1024, with a cap of 8192. At most 8 generations run at once, so reads
always have room. The MLX backend ignores `tools` and `logprobs` and does not return the thought.
