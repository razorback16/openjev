# Other models: Laya, Verdict, CLM, JevK5 and Clef

The models OpenJev served before 1.0, still supported from their images (OpenJev 0.7's).
[DiffusionGemma](diffusiongemma.md), also from 0.7, is one of OpenJev 1.0's top models, and
[d1-2B and d1-3B](d1.md) run from OpenJev 1.0's d1 image.
The settings every backend shares are in [settings.md](settings.md).

In OpenJev 1.0's compose each is a profile of the same name: its own container beside the two
top models, whose `decider` container passes its requests on. Name the profile and add the
model's route to `OPENJEV_OTHER_ROUTES`:

```bash
git clone https://github.com/razorback16/openjev && cd openjev
OPENJEV_OTHER_ROUTES=laya-1.0=http://laya:8080,verdict-1.4=http://verdict:8080 \
  OPENJEV_HARDWARE=rtxpro6000 docker compose --profile laya --profile verdict up -d
curl localhost:8080/v1/models
```

| Profile | Route | GPU memory |
|---|---|---|
| `d1` | `d1-2b=http://d1:8080` (or `d1-3b=`, with `OPENJEV_D1=d1-3b`) | 5.4 GB (9.2 GB) |
| `laya` | `laya-1.0=http://laya:8080` | 2.5 GB |
| `verdict` | `verdict-1.4=http://verdict:8080` | 1.2 GB |
| `clm` | `clm-v0.1=http://clm:8080` | about 12 GB, `OPENJEV_CLM_GPU_UTIL` (default 0.12) |
| `jevk5` | `jevk5-0.3=http://jevk5:8080` | about 12 GB, `OPENJEV_JEVK5_GPU_UTIL` (default 0.12) |
| `clef` | `clef-flash-1.0=http://clef:8080` (or `clef-1.0=`, with `OPENJEV_CLEF_BACKEND=clef`) | Blackwell, `OPENJEV_CLEF_GPU_UTIL` (default 0.15) |

On an RTX PRO 6000 the top models leave about 14 GB. On 24 GB GPUs they leave none, so run these
on their own there: each image serves `:8080` itself (the `docker run` lines below).

Compose pulls their images. To build them, build the torch 2.13 base first. They share its CUDA,
Python and PyTorch layers (about 8.7 GB on disk). Tag each image as compose names it, so compose
uses it instead of pulling (`docker compose build` would also rebuild the top models' image, which
they start after):

```bash
docker build -f docker/Dockerfile.base --build-arg TORCH_VERSION=2.13.0 -t razorback16/openjev-base:cu130-torch2.13 .
docker build -f docker/Dockerfile.laya -t razorback16/openjev-laya:0.7.0 .
docker build -f docker/Dockerfile.verdict -t razorback16/openjev-verdict:0.7.0 .
docker build -f docker/Dockerfile.clm -t razorback16/openjev-clm:0.7.0 .
docker build -f docker/Dockerfile.jevk5 -t razorback16/openjev-jevk5:0.7.1 .
docker build -f docker/Dockerfile.clef -t razorback16/openjev-clef:0.7.2 .
```

OpenJev 0.7's DiffusionGemma image, `razorback16/openjev-diffusiongemma:0.7.0`, is still built by
`docker/Dockerfile.diffusiongemma`; OpenJev 1.0's image serves DiffusionGemma on vLLM 0.34.

## Laya and Verdict

Laya and Verdict are small System One models that other people built and trained. The credit
is theirs. OpenJev only puts them behind the same API. Each is a bidirectional encoder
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

Each model runs in its own container (`OPENJEV_BACKEND=laya` or `verdict`): in compose, the `laya`
and `verdict` profiles. The `decider` container sends their requests to them (their routes in
`OPENJEV_OTHER_ROUTES`), so `:8080` serves them beside the two top models. `/v1/models` lists a
routed model even when its container is stopped. A request for it then gets a 503. On a GPU both
models use bf16 weights and need about 3.7 GB together, which the `rtxpro6000` settings leave free.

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
| `OPENJEV_ENCODER_BATCH` | `16` | the most questions in one forward pass. A larger request uses more passes. |

`OPENJEV_DEVICE` (`cuda` or `cpu`) picks where they run. [Limits and billing](#limits-and-billing)
covers how they cut long states. Also:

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

## CLM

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

In compose: `--profile clm` and the route `clm-v0.1=http://clm:8080`. CLM runs its own vLLM;
`OPENJEV_CLM_GPU_UTIL` (default 0.12) is its share of the GPU.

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

## JevK5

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

In compose: `--profile jevk5` and the route `jevk5-0.3=http://jevk5:8080`. `OPENJEV_JEVK5_GPU_UTIL`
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

## Clef

[Clef and Clef-flash](https://blog.cloudflare.com/clef-decision-models) are Cloudflare's models;
the credit is theirs. [Clef](https://huggingface.co/Cloudflare/clef) is Qwen3.8-27B and
[Clef-flash](https://huggingface.co/Cloudflare/clef-flash) is Qwen3.5-9B, each with its vision
encoder and a small transformer head over the final hidden states. The head scores every option
of every question in one forward pass, so the questions of a request are read together and the state is read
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
(`a3e0243b`), without its DiffusionGemma patches, so Clef can move to a newer vLLM on its own.
It serves Clef-flash by default; `OPENJEV_BACKEND=clef` serves the 27B.

```bash
docker build -f docker/Dockerfile.clef -t openjev-clef .   # after the base, as above
docker run -d --gpus all --ipc host -p 127.0.0.1:8085:8080 \
  -v ~/.cache/huggingface:/root/.cache/huggingface openjev-clef
```

In compose: `--profile clef` and the route `clef-flash-1.0=http://clef:8080`. `OPENJEV_CLEF_GPU_UTIL`
(default 0.15) is its share of the GPU; `OPENJEV_CLEF_BACKEND=clef` serves the 27B instead.

| Variable | Default | Meaning |
|---|---|---|
| `OPENJEV_CLEF_MODEL` | `simonlehmann/clef-NVFP4` or `alpha-x-ai/clef-flash-NVFP4` | the weights: a Hugging Face repo or a local directory with Clef's head and `joint_schema_model.py` |
| `OPENJEV_CLEF_MAX_TOKENS` | `16384` | longest read, images and questions included |
| `OPENJEV_GPU_UTIL` | `0.85` here | vLLM's `gpu_memory_utilization` |
| `OPENJEV_MAX_NUM_SEQS` | `64` | requests vLLM reads at once |

## Limits and billing

Laya, Verdict, CLM and JevK5 take text only: `images`, `steps` above 1, `samples` above 1,
`think` and `sequential` get a 400. Clef takes images; the rest get a 400.

| Model | Longest read | A longer state | `usage.input_tokens` counts |
|---|---|---|---|
| `laya-1.0` | 1,024 tokens, options included | is cut, with no error | what the model read. Each question reads the state again |
| `verdict-1.4` | 512 tokens, options included | is cut, with no error | what the model read. Each question reads the state again |
| `clm-v0.1` | 2,048 tokens | loses its start, so the question (which comes last) survives. Upstream CLM cuts the end ([CLM PR #6](https://github.com/Contrastive-LM/CLM/pull/6)) | only the texts it had to embed, so a repeated request reports 0 |
| `jevk5-0.3` | 16,384 tokens | gets a 400, never a cut | every pass, as JevK5 does. Each question reads the state again |
| `clef-1.0`, `clef-flash-1.0` | 16,384 tokens, images and questions included | loses its end, as Cloudflare's code cuts it, with no error. Questions or images that fill the window alone get a 400 | the one read, images included |

## Caveats

- The `clm` and `jevk5` images pin 0.5's vLLM commit (`1b3b88ec`), without the vLLM changes
  DiffusionGemma's image makes ([DiffusionGemma caveats](diffusiongemma.md#caveats)).
