# OpenJev 1.0's checkpoints, reference and measurements

The scripts that made the quantized pplx-decider-v1.3 checkpoints OpenJev 1.0 serves on 24 GB
GPUs and on Blackwell, and that measured them against Perplexity's own runtime. They run in the
work image, which has Perplexity's `pplx_decider` requirements and llm-compressor:

```bash
docker build -f docker/Dockerfile.base -t razorback16/openjev-base:cu130-torch2.14 .
docker build -f scripts/decider/Dockerfile.quantize -t decider-work scripts/decider
C=$(python -c "from huggingface_hub import snapshot_download as s; print(s('perplexity-ai/pplx-decider-v1.3', revision='1e8da83870a39a7213293b152d895c69ca8182e1'))")
W="docker run --rm --gpus all -v $C:/ckpt:ro -v $PWD/scripts/decider:/w -v $HOME/models:/out decider-work python -I"
```

## Request sets

`refset.py OUT_DIR` builds `eval.jsonl` (JevBench public, public-dataset validation samples,
multi-question requests, 8k-24k-token states and generated images: 632 requests, 730 scored
answers) and `calib.jsonl` (train splits only, for calibration). Set `JEVBENCH` to a
[JevBench](https://github.com/fstandhartinger/jevbench) checkout.

## The bf16 reference

`ref.py /ckpt sets/eval.jsonl ref_bf16.jsonl` runs Perplexity's `pplx_decider` (its reference
path, `fast=False`, separate mode) on one GPU with 60 GB or more. Every measurement compares with it.

## Quantizing

| Checkpoint | For | How |
|---|---|---|
| `pplx-decider-v1.3-W8A8-sq80-gdn16` (27 GiB) | 24 GB GPUs: 2x RTX 3090, 2x RTX 4090 | `smooth_stats.py /ckpt sets/calib.jsonl stats.pt 160`, then `GDN=w8a16 smooth_quant.py /ckpt stats.pt /out/pplx-decider-v1.3-W8A8-sq80-gdn16 0.8` |
| `pplx-decider-v1.3-W4A16-GPTQ` (15 GiB) | one 24 GB GPU: RTX 3090, RTX 4090 | `w4a16.py /ckpt sets/calib.jsonl /out/pplx-decider-v1.3-W4A16-GPTQ 512 4096` on a 24 GB GPU (layer by layer, the bf16 model in RAM; 13 minutes on an RTX 3090) |
| `pplx-decider-v1.3-FP8` (31 GiB) | Blackwell: RTX PRO 6000 | `quant.py /ckpt /out/pplx-decider-v1.3-FP8 FP8_DYNAMIC` |

Both quantize the MLPs of all 64 layers and the projections of the 16 full-attention layers
(the selection of AMD's Qwen3.8-27B W8A8); the vision tower, the embeddings and the readout stay
bf16. The W8A8 checkpoint first folds SmoothQuant scales (alpha 0.8, from activation statistics
of Decider's own prompts) into the norms, and quantizes the Gated DeltaNet projections to int8
weights only: int8 activations there flip confident answers. Both run on the CPU
(`-e CUDA_VISIBLE_DEVICES=`) in about 200 GB of memory, or on a GPU that holds the bf16 model.
vLLM has no int8 kernels on Blackwell workstation GPUs (sm_120), hence FP8 there.

The W4A16 checkpoint is GPTQ (int4, groups of 128, static activation order) of every linear of the
language layers, the Gated DeltaNet projections included, calibrated on 420 sequences of Decider's own
prompts in separate mode with noncausal attention. `METHOD=autoround` makes the AutoRound version of the
same selection: with 256 sequences and 200 steps per layer it agreed with bf16 less often (94.5%
against 97.7%). Published as
[razorback16/pplx-decider-v1.3-W4A16-GPTQ](https://huggingface.co/razorback16/pplx-decider-v1.3-W4A16-GPTQ).

## Measuring

- `cmp.py URL pplx-decider-v1.3 sets/eval.jsonl ref_bf16.jsonl [OUT.jsonl] [CONCURRENCY]`: top-answer
  agreement and mean |Δp| against the reference, per source, through a running OpenJev.
- `bench.py URL pplx-decider-v1.3 [SECONDS]`: requests per second and p50/p95 latency over states of
  1k-16k tokens, 3 and 8 questions, an image, at concurrency 1 and 16. One JSON line per cell.
- `kernel_check.py` (in the OpenJev 1.0 image): isolated mode's attention, convolution and
  delta-rule kernels against running each question as its own sequence. Run it on a new GPU
  before trusting isolated mode there:
  `docker run --rm --gpus all -v $PWD/scripts/decider:/s --entrypoint python razorback16/openjev:1.1.0 /s/kernel_check.py`
