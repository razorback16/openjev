# OpenJev 0.7's models

DiffusionGemma, Laya, Verdict, CLM, JevK5 and Clef. codiv.ai no longer serves them; they still
run from their images. The settings every backend shares are in [settings.md](settings.md).

```bash
git clone https://github.com/razorback16/openjev && cd openjev
docker compose -f docker-compose.0.7.yml up -d   # DiffusionGemma, Laya and Verdict on 127.0.0.1:8080
curl localhost:8080/v1/models
```

`--profile clm`, `--profile jevk5` and `--profile clef` add the others beside DiffusionGemma
([CLM](#clm), [JevK5](#jevk5), [Clef](#clef)).

## DiffusionGemma

### How it reads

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

### Backends

DiffusionGemma has two backends that serve the same API. Select one by hardware:

| | vLLM (default) | MLX |
|---|---|---|
| Hardware | NVIDIA GPU with more than 24 GB, or two 24 GB GPUs | Apple silicon, about 16 GB free (more in service, see [Apple silicon](#apple-silicon)) |
| Setup | Docker image | `pip install -e '.[mlx]'` |
| Reads | up to 64 in flight | one at a time |
| `images`, `steps` > 1, `think` | yes | yes |
| Text generation | yes | yes, streaming included |

### NVIDIA GPU

You need an NVIDIA GPU with more than 24 GB of memory, or two 24 GB GPUs, for the NVFP4
checkpoint. It runs on one RTX PRO 6000 Blackwell (sm_120) and, from 1.0.0, on two RTX 3090
(Ampere, sm_86):

```bash
docker run -d --gpus all --ipc=host -p 127.0.0.1:8080:8080 \
  -e OPENJEV_VLLM_ARGS="--tensor-parallel-size 2" \
  -v ~/.cache/huggingface:/root/.cache/huggingface razorback16/openjev-diffusiongemma:1.0.0
```

The weights take about 18 GB, and vLLM 0.34 computes prompt logprobs, which OpenJev reads, in
chunks of 1 GiB of logits. On one 24 GB GPU no setting of `OPENJEV_GPU_UTIL` leaves room for both
that chunk and a KV cache: measured on an RTX 3090, 90% leaves no KV cache and 95% or more runs
out of memory in the warm-up.

The checkpoint keeps its KV cache in FP8, and the Triton attention backend reads FP8 only on GPUs
with native FP8: compute capability 8.9 and up (Ada, Hopper, Blackwell). On older GPUs, such as
the RTX 3090 or the A100, vLLM refuses to start with it ("FP8 KV cache is not supported by the
Triton attention backend"), so from 1.0.0 the image keeps the KV cache in bf16 there.
`OPENJEV_KV_CACHE_DTYPE` sets it.

The image [`razorback16/openjev-diffusiongemma`](https://hub.docker.com/r/razorback16/openjev-diffusiongemma)
runs vLLM and the API server in one container, on CUDA 13, with the two changes to vLLM in
[Caveats](#caveats). Its 1.0.0 tag is OpenJev 1.0's image on vLLM 0.34 (the same as
`razorback16/openjev:1.0.0` with `OPENJEV_BACKEND=diffusiongemma`). Its 0.7.0 tag, also
`razorback16/openjev:0.7.0`, has the October 2026 vLLM commit that OpenJev 0.7 shipped.

The quick start above runs it with compose. Alone:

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
# the other 0.7 images, each with its own Dockerfile in docker/, start from the torch 2.13 base
docker build -f docker/Dockerfile.base --build-arg TORCH_VERSION=2.13.0 -t razorback16/openjev-base:cu130-torch2.13 .
docker compose -f docker-compose.0.7.yml build
```

The 0.7 images share the base's CUDA, Python and PyTorch layers (about 8.7 GB on disk), so a
server that runs DiffusionGemma 0.7, Laya and Verdict stores about 21 GB in total. vLLM listens
only inside the container. Set `OPENJEV_UPSTREAM` to use a vLLM server that you already run.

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

Each model runs in its own container (`OPENJEV_BACKEND=laya` or `verdict`). The quick start runs
both beside DiffusionGemma on the same GPU. The `openjev` container sends their requests to them
(`OPENJEV_MODEL_ROUTES`), so `:8080` serves all three models. `/v1/models` lists a routed model even
when its container is stopped. A request for it then gets a 503. On a GPU both models use bf16
weights and need about 3.7 GB together. Set `OPENJEV_GPU_UTIL` to keep that memory free.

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

Next to DiffusionGemma, run `docker compose -f docker-compose.0.7.yml --profile clef up -d` and add
`clef-flash-1.0=http://clef:8080` to `OPENJEV_MODEL_ROUTES`. `OPENJEV_CLEF_GPU_UTIL` (default 0.15)
is its share of the GPU; `OPENJEV_CLEF_BACKEND=clef` serves the 27B instead.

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

- The vLLM image (vLLM 0.34, and DiffusionGemma's 0.7.0 image at an October 2026 commit) makes
  two changes to vLLM for DiffusionGemma. A build fails if either change no longer applies.
  - It raises the limit of exact label ids per request from 128 to 512, for choices of up to
    255 options.
  - `docker/patches/vision_prefix_lm.py` gives image tokens bidirectional attention, as the
    checkpoint config asks. Upstream vLLM does this for Gemma4 but not yet for DiffusionGemma.
- The `clm` and `jevk5` images still pin 0.5's vLLM commit (`1b3b88ec`), with neither change.
- Answer quality is the quality of DiffusionGemma 26B-A4B in this mode. Evaluate it on your own
  tasks before you rely on it.
