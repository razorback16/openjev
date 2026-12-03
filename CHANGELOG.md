# Changelog

## 1.0.0 (2026-11-30)

OpenJev 1.0's two top models are Perplexity's pplx-decider-v1.3, new, and DiffusionGemma, both in
the `openjev` 1.0.0 image; Liquid AI's d1-2B is new in `openjev-d1` 1.0.0. A 0.7 setup moves up
with `OPENJEV_BACKEND=diffusiongemma`. OpenJev 0.7's other models keep their 0.7 images, unchanged,
as compose profiles beside the top two.

- Models go by their own names: `pplx-decider-v1.3` and `diffusiongemma-26b` (for reads too,
  not only text generation). `openjev-latest` is the server's default model. The old names,
  `openjev-1.0` and `openjev-0.1`, still work but are not listed in `/v1/models`.
- `pplx-decider-v1.3` (`openjev-latest`): Perplexity's
  [pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) (27B) on vLLM 0.34,
  as vLLM's own `D3ForSequenceClassification`. Prompts come from the checkpoint's own protocol
  code, and the readout goes through its calibrated temperature. Up to 32,768 tokens per
  request, text and images.
- Isolated question layout, the default (`OPENJEV_DECIDER_MODE=isolated`): the state is read
  once for all of a request's questions, as Perplexity trained the model, 2x to 8x faster than
  reading each question on its own (`separate`, still available).
- `d1-2b`: Liquid AI's [d1-2B](https://huggingface.co/LiquidAI/d1-2B) in bf16 on Liquid AI's own
  transformers code (`trust_remote_code`, pinned revision), which reads all of a request's
  questions in one pass. OpenJev batches concurrent requests into one forward pass, up to 8,192
  tokens (`OPENJEV_D1_BATCH_TOKENS`). JevBench public: 76.6%.
- `d1-3b`: Liquid AI's [d1-3B](https://huggingface.co/LiquidAI/d1-3B) (3.1B, LFM2.5-VL-3B,
  32,768 tokens) in the same `openjev-d1` image and on the same code, with
  `OPENJEV_BACKEND=d1-3b` (`OPENJEV_D1=d1-3b` in compose). JevBench public: 74.9%.
- The d1 image compiles the model with `torch.compile`, one layer at a time, and warms up a grid
  of request shapes before `/health` answers, so no request waits for a compile; a shape the
  warm-up missed is read without compiling (`OPENJEV_D1_COMPILE`). The `d1-cache` volume keeps
  the kernels across restarts. d1 then limits its GPU memory to the warm-up's peak plus 0.25 GiB
  (`OPENJEV_D1_GPU_MEMORY` sets it instead), and in compose starts after the two top models are
  healthy.
- `OPENJEV_DEVICE=cuda:0,cuda:1` splits d1-2B over two GPUs, about 2.8 GB on each, at about
  the speed of one. On two RTX 3090s, d1-2B reads
  a 100-token state at 104 req/s and a 1k-token state at 25 req/s (32 at a time). d1-3B runs on
  one GPU.
- One `docker-compose.yml`: pplx-decider-v1.3 and DiffusionGemma, each in its own container, with
  the decider container serving `:8080` and passing DiffusionGemma's requests (`/v1/chat/completions`
  included) to the other. `OPENJEV_HARDWARE` picks a folder in `docker/hardware` with a settings file
  for each model (`<model>.env`): `rtx3090x2` and `rtx4090x2` run one model on each GPU, `rtxpro6000`
  both on the one GPU. On one 24 GB GPU, `rtx3090` and `rtx4090` run either model alone in the
  `solo` service (`OPENJEV_SOLO=pplx-decider-v1.3` or `diffusiongemma-26b`); the paired services
  refuse to start there with a message that says so. The other models (d1, Laya, Verdict, CLM, JevK5, Clef) are profiles of the same compose,
  passed on by the decider container through `OPENJEV_OTHER_ROUTES`.
- pplx-decider-v1.3 on one 24 GB GPU at the full 32,768 tokens:
  [razorback16/pplx-decider-v1.3-W4A16-GPTQ](https://huggingface.co/razorback16/pplx-decider-v1.3-W4A16-GPTQ),
  int4 weights made with GPTQ on Decider's own prompts (`scripts/decider/w4a16.py`), 15 GiB. 97.7% top-answer
  agreement with Perplexity's runtime (isolated mode; bf16 98.4%), JevBench public 89.6%. A fixed
  0.8 GB cache (`OPENJEV_KV_CACHE_BYTES`) holds 8 sequences' Gated DeltaNet state, where vLLM's own
  sizing leaves none at 32k.
- W8A8 (int8, two 24 GB GPUs) and FP8 (RTX PRO 6000) quantizations made by `scripts/decider`.
  Measured agreement with Perplexity's runtime: 98.2% to 98.6% of top answers in isolated mode,
  99.3% in separate mode.
- One vLLM image, `docker/Dockerfile`, on vLLM 0.34 and a new base,
  `openjev-base:cu130-torch2.14`, serves both pplx-decider-v1.3 and DiffusionGemma.
  `OPENJEV_BACKEND` picks the model a container serves: `decider` (the default) or
  `diffusiongemma` (0.7's name, `vllm`, still works). It is published three times, the same
  layers with another default: `openjev` and `openjev-decider` (pplx-decider-v1.3) and
  `openjev-diffusiongemma` (DiffusionGemma).
- DiffusionGemma moves from an October 2026 vLLM commit to vLLM 0.34, with the same two
  changes; `docker/patches/vision_prefix_lm.py` follows the helper vLLM 0.34 moved. Its 0.7.0
  image stays as `openjev-diffusiongemma:0.7.0` (and `openjev:0.7.0`), and
  `docker/Dockerfile.diffusiongemma` still builds it. Measured against 0.7.0 on an RTX PRO 6000
  (724 answers): the same JevBench public accuracy (81.4%); 95.9% of top answers agree, where
  each version agrees with a rerun of itself on 98% to 98.5%; images agree 100%. Speed is the
  same from 2k-token states up; states of about 50 tokens take 10 ms longer (40 ms instead of
  30 ms at one request at a time).
- A container that routes a text model to another container passes `/v1/chat/completions` through
  too, streams included.
- `/health` answers 503 (`engine_dead`) when the vLLM engine inside the server has died (a CUDA
  out-of-memory error, say) while the API server stays up, so the container's healthcheck fails
  and it can be restarted.
- `GET /health?routes=1` adds each routed container's own health, from its `/health` (2 s
  timeout, no read), so a server in front of DiffusionGemma can report both models at once.
- MLX chat streaming: the end marker is queued once, behind every pending chunk, so a slow reader
  no longer loses all of its text and a fast reply no longer arrives empty.
- An image that decodes from base64 but is not a valid image gets a 400 from pplx-decider-v1.3 and
  Clef, as it already did from d1, instead of a 500.
- DiffusionGemma starts on GPUs without native FP8, such as two RTX 3090s: its checkpoint's FP8
  KV cache made vLLM's Triton attention refuse them (it needs compute capability 8.9). The image
  now keeps the KV cache in bf16 there; `OPENJEV_KV_CACHE_DTYPE` sets it.
- DiffusionGemma fits one 24 GB GPU at 32,768 tokens: vLLM 0.34 computed prompt logprobs 1,024
  tokens at a time, 1 GiB of logits, which left no KV cache. `OPENJEV_PROMPT_LOGPROB_CHUNK=256`
  computes a quarter at a time, with the same logprobs. On one RTX 3090: JevBench public 81.4%.
- DiffusionGemma is one of OpenJev 1.0's two top models, beside pplx-decider-v1.3, with its own
  page, `docs/diffusiongemma.md`. The other models' page is `docs/other-models.md` (was
  `docs/openjev-0.7.md`).
- The README is a short overview: the models, their accuracy (the Jev Decision Index and
  JevBench public), their speed on one RTX PRO 6000 and on two RTX 3090s, how each model's
  answers are read, and the APIs. The detail moves to `docs/`: `pplx-decider.md`, `d1.md`,
  `diffusiongemma.md`, `other-models.md`, `speed.md`, `api.md` and `settings.md`.

## 0.7.2 (2026-10-12)

Only the new `openjev-clef` image is released at 0.7.2.

- Clef and Clef-flash get their own image, `openjev-clef` (`docker/Dockerfile.clef`), instead of
  running from the OpenJev image. It has the same vLLM commit without the DiffusionGemma patches,
  so Clef can move to a newer vLLM independently. It serves Clef-flash by default.

## 0.7.1 (2026-10-12)

Only `openjev-jevk5` is released at 0.7.1; the other images stay at 0.7.0.

- JevK5 moves to v0.3, the checkpoint alibiserikbay/JevK5 now publishes (since 2026-09-25), and
  its id is `jevk5-0.3`; `jevk5-0.2` is no longer served. The image installs `jevk5` 0.3.3, whose
  prompt is unchanged, and a question with more than 16 options now uses the checkpoint's
  `knockout_temperature`, as JevK5's own runtime does. On JevBench's 231 public items OpenJev
  matches JevK5's published v0.3 run: the same input tokens on all 231 and the same top answer
  on 230 (the other is an exact tie).

## 0.7.0 (2026-10-12)

All five images (`openjev`, `openjev-laya`, `openjev-verdict`, `openjev-clm`, `openjev-jevk5`) are
released at 0.7.0, so every backend answers `/v1/decisions`.


- `POST /v1/decisions` serves OpenAI's
  [Decisions API](https://developers.openai.com/api/docs/guides/decisions), so the OpenAI SDKs'
  `client.decisions.create` works against OpenJev. A decision is translated into a
  `/v1/systemone` request and read the same way, so the same questions get the same answers, on
  every backend and through `OPENJEV_MODEL_ROUTES`. Its errors use OpenAI's shape.
- New models: Cloudflare's [Clef](https://huggingface.co/Cloudflare/clef) (`clef-1.0`, 27B) and
  [Clef-flash](https://huggingface.co/Cloudflare/clef-flash) (`clef-flash-1.0`, 9B), as
  simonlehmann's and alpha-x-ai's NVFP4/FP8 quantizations, with `OPENJEV_BACKEND=clef` or
  `clef-flash` in the OpenJev image. Each reads all of a request's questions in one forward pass:
  vLLM runs the backbone in the API server, and Cloudflare's head runs in its pooler. They take
  images.
- `confidence()` of a one-option distribution is 1.0 (#11). No request reached it.

## 0.6.0 (2026-10-06)

- vLLM is pinned to upstream main at
  [`a3e0243b`](https://github.com/vllm-project/vllm/commit/a3e0243b1c3ea313b902a43b0f6559fb4148ff81)
  (0.30.1rc1.dev707), up from `1b3b88ec` (the #57250 merge). It has every DiffusionGemma change
  merged after #57250:

  | PR | Change |
  |---|---|
  | [#58216](https://github.com/vllm-project/vllm/pull/58216) | Constrained reads: a read can score only its label tokens |
  | [#58226](https://github.com/vllm-project/vllm/pull/58226) | One-pass kernel for the sampler statistics |
  | [#51994](https://github.com/vllm-project/vllm/pull/51994) | The attention mask no longer freezes under CUDA graph replay |
  | [#48521](https://github.com/vllm-project/vllm/pull/48521) | The LM head gets the checkpoint's quantization config |

  Both image patches (512 label ids, bidirectional image attention) are still needed and still
  apply. The `clm` and `jevk5` images stay on `1b3b88ec`.
- New setting `OPENJEV_CONSTRAINED=1` sends #58216's `diffusion_constrained`. It is off by
  default: the logprobs come back normalized over the labels, which changes the entropy that
  triggers re-reads. With it on, reads were about 10% faster one at a time and 178 of 180 answers
  were the same.
- Accuracy against 0.5.0 on 2,501 labeled text questions (choice and yes/no) from the v6
  fast-dev set: 76.7% against 77.0%. 0.5.0 alone was right on 35 and 0.6.0 alone on 28, within
  run-to-run noise. Images and scores were not re-measured.
- `scripts/bench.py` and a README throughput table by state length, up to the 64K window
  ([#5](https://github.com/razorback16/openjev/issues/5)).
