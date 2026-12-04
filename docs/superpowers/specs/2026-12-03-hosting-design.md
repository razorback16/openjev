# One way to host any models on any GPUs

## Why

Hosting OpenJev 1.0 took a different recipe for every layout: a paired decider + diffusiongemma
service, a `solo` service for one 24 GB GPU (`OPENJEV_SOLO`), profiles for the other models with
routes typed into `OPENJEV_OTHER_ROUTES`, ten near-duplicate preset files under `docker/hardware`
picked by `OPENJEV_HARDWARE`, a refuse-guard in the entrypoint, and hand-set GPU memory shares and
start order on a shared GPU. The user wants one streamlined way: say which models run on which
GPUs, and `docker compose up -d`.

## Goals

- One recipe for every layout: list models, give each a GPU.
- No routes, preset folders or memory shares to set by hand; settings follow from the GPU.
- A model that doesn't fit its GPU stops with a message naming the model, the GPU and what to change.

Non-goals: a launcher or generated compose file; several replicas of one model; automatic tensor
parallelism over several GPUs (still `OPENJEV_TENSOR_PARALLEL`); resizing the 0.7 images' models.

## Approaches

1. **Compose profiles + gateway (picked).** One service per model, each a profile, its GPU from
   `<MODEL>_GPU`; a small always-on `gateway` holds :8080 and learns which models are up. Plain
   Compose, `.env` holds the choice. Picked: it covers every layout we serve with no new tool.
2. Launcher script that writes the compose file from a list. Most flexible, can check GPUs before
   start, but adds a host tool and a generated file to keep in sync.
3. One container starting several models. Ruled out: the models ship in different images.

## Design

- `.env`: `COMPOSE_PROFILES=decider,diffusiongemma` (any of decider, diffusiongemma, d1, laya,
  verdict, clm, jevk5, clef) and `DECIDER_GPU=0`, `DIFFUSIONGEMMA_GPU=1`, ... (default 0).
- **gateway** (`OPENJEV_BACKEND=gateway`, image `openjev-gateway`, no GPU, slim Python): polls every
  model service's `/health` and `/v1/models` (`OPENJEV_GATEWAY_BACKENDS`, every service in the
  compose file; one that isn't running doesn't resolve) and routes `/v1/systemone`,
  `/v1/decisions` and `/v1/chat/completions` by model name. Old names (`openjev-1.0`,
  `openjev-0.1`) map to their model; `openjev-latest`, `jev-latest`, `jev-preview` go to the
  default model (`OPENJEV_DEFAULT_MODEL`, else pplx-decider-v1.3, else DiffusionGemma, else the
  first up). `/v1/models` lists the models that are up. `/health?routes=1` keeps its shape.
- **Sizing** (`openjev/sizing.py`, run by the entrypoint before the model starts): from the GPU it
  is given (memory, compute capability) it fills each setting the environment leaves empty, from
  one table that replaces `docker/hardware`:
  - under 64 GiB: the model takes the card (decider int4 GPTQ, fixed 0.8 GB cache, 0.96;
    DiffusionGemma 32,768 tokens, prompt logprobs 256 at a time, 0.93);
  - 64 GiB and up: a fixed share sized on the RTX PRO 6000 (decider FP8 from `/models`, 0.5 of
    96 GB; DiffusionGemma 65,536 tokens, 0.35 of 96 GB), so both fit beside d1;
  - d1 on several GPUs splits over them.
  Then it checks free memory and stops with a message if the model doesn't fit.
- Start order on a shared GPU: Compose `depends_on` with `required: false`, which only applies when
  the other model's profile is on.
- Per-model overrides: `docker-compose.override.yml` (Compose's own), or the variables kept in the
  compose file.
- Removed: `docker/hardware`, `solo`, `OPENJEV_HARDWARE`, `OPENJEV_SOLO`, `OPENJEV_OTHER_ROUTES`,
  `OPENJEV_ONE_MODEL`/`OPENJEV_PAIRED`. `OPENJEV_MODEL_ROUTES` stays for containers outside compose.

## Left to the builder

Gateway refresh interval, exact messages, the gateway image's base, test layout.
