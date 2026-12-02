# Speed

Every OpenJev model, measured with the same requests on two setups, 2026-12-01: one RTX PRO 6000
Blackwell (96 GB), and two RTX 3090 (24 GB each, NVLink). One model ran on the GPUs at a time,
from its released image, with nothing else on the GPUs.

## Method

- Each request asks 3 questions drawn from JevBench public's 231, about a state cut from
  JevBench's states to the length shown (about 4 characters a token). The image cell adds a
  1,600 × 1,000 PNG to a 1k-token state.
- Each cell runs for 20 s (30 s for states of 4k tokens or more): once with 1 request at a time,
  once with 16. Every state is a fresh cut, so prefix caching does not help.
- Client and server ran on the same machine, so no network time is included.

| Model | RTX PRO 6000 | 2x RTX 3090 |
|---|---|---|
| `pplx-decider-v1.3` | FP8 checkpoint, the `rtxpro6000` settings alone on the GPU | W8A8 checkpoint, tensor parallel over both ([settings](pplx-decider.md)). One GPU: [below](#1x-rtx-3090-pplx-decider-v13) |
| `diffusiongemma-26b` | NVFP4, `razorback16/openjev-diffusiongemma:1.0.0` | the same, bf16 KV cache, tensor parallel over both. One GPU: [below](#1x-rtx-3090-diffusiongemma) |
| `d1-2b` | bf16 | bf16, split over both (`OPENJEV_DEVICE=cuda:0,cuda:1`) |
| `d1-3b` | bf16 | bf16, one GPU |
| `clef-1.0`, `clef-flash-1.0` | NVFP4, `razorback16/openjev-clef:0.7.2` | needs Blackwell |
| `jevk5-0.3`, `clm-v0.1` | their 0.7 images | their 0.7 images, one GPU |
| `laya-1.0`, `verdict-1.4` | their 0.7 images, bf16 | the same, one GPU |

## Median latency and throughput

Median latency with 1 request at a time · requests per second with 16 at a time. A blank cell is
past the model's limit (d1-2B reads 8k tokens; JevK5, CLM, Laya and Verdict take no images) or was
not measured.

### RTX PRO 6000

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

### 2x RTX 3090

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

### 1x RTX 3090: pplx-decider-v1.3

`pplx-decider-v1.3` on one RTX 3090 with the int4 GPTQ checkpoint at 32,768 tokens
(see [one 24 GB GPU](pplx-decider.md)).

| Model | 100 tokens | 1k tokens | 4k tokens | 16k tokens | 1k tokens + image |
|---|---:|---:|---:|---:|---:|
| `pplx-decider-v1.3` | 236 ms · 4.6/s | 717 ms · 1.4/s | 2.37 s · 0.4/s | 12.1 s · 0.09/s | 1.58 s · 0.6/s |

### 1x RTX 3090: DiffusionGemma

`diffusiongemma-26b` on one RTX 3090 with `OPENJEV_PROMPT_LOGPROB_CHUNK=256`,
`OPENJEV_MAX_MODEL_LEN=32768` and `OPENJEV_GPU_UTIL=0.93`
(see [DiffusionGemma on NVIDIA GPUs](diffusiongemma.md#nvidia-gpu)).

| Model | 100 tokens | 1k tokens | 4k tokens | 16k tokens | 1k tokens + image |
|---|---:|---:|---:|---:|---:|
| `diffusiongemma-26b` | 167 ms · 12/s | 304 ms · 2.9/s | 800 ms · 0.8/s | 4.0 s · 0.1/s | 381 ms · 2.3/s |

## Tail latency

p95 with 1 at a time / median with 16 at a time / p95 with 16 at a time.

### RTX PRO 6000

| Model | 100 tokens | 1k tokens | 4k tokens | 16k tokens | 1k tokens + image |
|---|---:|---:|---:|---:|---:|
| `pplx-decider-v1.3` | 77 ms / 914 ms / 978 ms | 236 ms / 3.1 s / 3.2 s | 756 ms / 10.8 s / 16.1 s | 3.4 s / 41.0 s / 48.7 s | 496 ms / 7.4 s / 7.9 s |
| `diffusiongemma-26b` | 93 ms / 446 ms / 488 ms | 123 ms / 814 ms / 886 ms | 255 ms / 2.3 s / 2.6 s | 912 ms / 10.8 s / 11.1 s | 153 ms / 1.1 s / 1.2 s |
| `d1-2b` | 12 ms / 87 ms / 96 ms | 22 ms / 248 ms / 266 ms | 61 ms / 795 ms / 833 ms |  | 96 ms / 778 ms / 798 ms |
| `d1-3b` | 13 ms / 105 ms / 362 ms | 30 ms / 425 ms / 521 ms | 93 ms / 1.2 s / 1.3 s | 377 ms / 5.1 s / 5.5 s | 151 ms / 1.6 s / 1.7 s |
| `clef-1.0` | 67 ms / 749 ms / 761 ms | 150 ms / 1.7 s / 1.8 s | 442 ms / 5.5 s / 5.8 s |  | 290 ms / 3.8 s / 4.0 s |
| `clef-flash-1.0` | 30 ms / 200 ms / 249 ms | 51 ms / 536 ms / 582 ms | 148 ms / 1.8 s / 1.9 s |  | 111 ms / 1.2 s / 1.2 s |
| `jevk5-0.3` | 47 ms / 341 ms / 418 ms | 104 ms / 965 ms / 1.1 s | 307 ms / 2.6 s / 3.1 s |  |  |
| `clm-v0.1` | 29 ms / 104 ms / 137 ms | 61 ms / 523 ms / 750 ms |  |  |  |
| `laya-1.0` | 12 ms / 161 ms / 175 ms | 23 ms / 326 ms / 337 ms |  |  |  |
| `verdict-1.4` | 8 ms / 103 ms / 111 ms | 11 ms / 118 ms / 130 ms |  |  |  |

### 2x RTX 3090

| Model | 100 tokens | 1k tokens | 4k tokens | 16k tokens | 1k tokens + image |
|---|---:|---:|---:|---:|---:|
| `pplx-decider-v1.3` | 141 ms / 1.5 s / 1.6 s | 411 ms / 5.2 s / 5.4 s | 1.3 s / 15.8 s / 23.2 s | 5.3 s / 54.8 s / 74.6 s | 866 ms / 11.1 s / 12.1 s |
| `diffusiongemma-26b` | 145 ms / 893 ms / 1.0 s | 256 ms / 2.2 s / 2.4 s | 593 ms / 6.7 s / 7.0 s | 2.5 s / 29.6 s / 32.1 s | 318 ms / 2.5 s / 2.7 s |
| `d1-2b` | 24 ms / 244 ms / 281 ms | 57 ms / 701 ms / 755 ms | 168 ms / 2.2 s / 2.3 s |  | 206 ms / 2.2 s / 2.2 s |
| `d1-3b` | 34 ms / 174 ms / 923 ms | 83 ms / 1.1 s / 1.4 s | 256 ms / 3.4 s / 3.6 s | 960 ms / 12.9 s / 14.3 s | 348 ms / 4.5 s / 4.6 s |
| `jevk5-0.3` | 112 ms / 1.1 s / 1.1 s | 309 ms / 2.8 s / 3.2 s | 937 ms / 8.3 s / 9.5 s |  |  |
| `clm-v0.1` | 104 ms / 474 ms / 521 ms | 266 ms / 2.7 s / 3.0 s |  |  |  |
| `laya-1.0` | 20 ms / 291 ms / 312 ms | 64 ms / 972 ms / 995 ms |  |  |  |
| `verdict-1.4` | 14 ms / 188 ms / 198 ms | 18 ms / 245 ms / 258 ms |  |  |  |

## Input tokens per request

The mean `usage.input_tokens` of a request in each cell, as billed. Laya, Verdict, CLM and
JevK5 read the state once per question, so they count it about three times; DiffusionGemma
reads an image as about 300 tokens, the vision-language models as about 1,500 to 1,800.

| Model | 100 tokens | 1k tokens | 4k tokens | 16k tokens | 1k tokens + image |
|---|---:|---:|---:|---:|---:|
| `pplx-decider-v1.3` | 384 | 1,322 | 4,258 | 16,971 | 2,838 |
| `diffusiongemma-26b` | 413 | 1,313 | 4,417 | 17,086 | 1,625 |
| `d1-2b` | 328 | 1,191 | 4,067 |  | 2,727 |
| `d1-3b` | 318 | 1,180 | 4,084 | 15,751 | 2,956 |
| `clef-1.0` | 572 | 1,490 | 4,510 |  | 3,033 |
| `clef-flash-1.0` | 575 | 1,511 | 4,473 |  | 3,014 |
| `jevk5-0.3` | 802 | 3,580 | 12,925 |  |  |
| `clm-v0.1` | 359 | 2,924 |  |  |  |
| `laya-1.0` | 519 | 2,926 |  |  |  |
| `verdict-1.4` | 545 | 1,536 |  |  |  |

## Measure your own

`scripts/speed.py` made these tables. It needs a checkout of
[JevBench](https://github.com/fstandhartinger/jevbench) for the states and questions:
`python scripts/speed.py --jevbench ../jevbench --model pplx-decider-v1.3 --out speed.jsonl --states 100,1000,4000,16000 --image`.
Each row it prints is one cell: median and p95 latency, and requests per second.

`scripts/bench.py` measures one server under rising concurrency:
`python scripts/bench.py --url http://127.0.0.1:8080`. Its docstring lists the options. Its
requests are not the ones above (it asks the README example's questions, with no image), so its
numbers are not comparable with these tables. `scripts/decider/bench.py` sends requests like
these (JevBench states and questions, the same image, 20 s cells at 1 and 16 at a time) over its
own grid of states and question counts.
