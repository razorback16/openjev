"""Settings that follow from the GPU a model container is given, so that no preset has to be picked.

docker/entrypoint.sh runs `python -m openjev.sizing` before the model starts. It looks at the
container's GPUs (CUDA_VISIBLE_DEVICES, from <MODEL>_GPU in docker-compose.yml), prints a shell
`export` for each setting the environment leaves empty, and checks that the model fits the memory
still free there; if it doesn't, it says so and exits 1. A setting already set is kept, so any of
them can be overridden. OPENJEV_SIZING=0 skips all of it.

  under 64 GiB (an RTX 3090 or 4090): the model takes the GPU. pplx-decider-v1.3 is the int4 GPTQ
    checkpoint at 32,768 tokens; DiffusionGemma runs at 32,768 tokens, its prompt logprobs 256
    tokens at a time.
  64 GiB and up (an RTX PRO 6000): each model takes a fixed share, sized on the RTX PRO 6000 so
    both fit with room for d1 beside them. pplx-decider-v1.3 is the FP8 checkpoint under /models
    in 48 GB; DiffusionGemma runs at 65,536 tokens in 34 GB.
  below compute capability 8.9 (Ampere), DiffusionGemma's KV cache is bf16: vLLM's Triton
    attention refuses the checkpoint's FP8 cache without native FP8.
  d1-2B given several GPUs splits over them.
  a model split over several GPUs with tensor parallelism (OPENJEV_TENSOR_PARALLEL, or
    --tensor-parallel-size in OPENJEV_VLLM_ARGS) is left to its own settings, but for the KV cache.
"""
import os
import re
import shlex
import sys

LARGE_GIB = 64
# shares of a large GPU, in GiB: half and 0.35 of the RTX PRO 6000's 95.6 GiB, as measured there
DECIDER_SHARE_GIB = 47.8
DIFFUSIONGEMMA_SHARE_GIB = 33.5
# d1 caps its memory at its warm-up's peak; about this much, per GPU
D1_GIB = {"d1": 5.5, "d1-3b": 9.5}

MODEL = {"decider": "pplx-decider-v1.3", "vllm": "diffusiongemma-26b", "d1": "d1-2b", "d1-3b": "d1-3b"}
GPU_VAR = {"decider": "DECIDER_GPU", "vllm": "DIFFUSIONGEMMA_GPU", "d1": "D1_GPU", "d1-3b": "D1_GPU"}
BACKEND = {"diffusiongemma": "vllm", "d1-2b": "d1"}


def share(gib, total_gib):
    return f"{min(gib / total_gib, 0.95):.2f}"


def tensor_parallel(backend, env):
    if backend == "decider":
        return int(env.get("OPENJEV_TENSOR_PARALLEL") or 1)
    m = re.search(r"(?:--tensor-parallel-size|-tp)[= ](\d+)", env.get("OPENJEV_VLLM_ARGS", ""))
    return int(m.group(1)) if m else 1


def defaults(backend, total_gib, capability, n_gpus=1, tp=1):
    """The settings for a model on a GPU of ``total_gib`` and ``capability`` (major, minor)."""
    large = total_gib >= LARGE_GIB
    if tp > 1:
        return {"OPENJEV_KV_CACHE_DTYPE": "bfloat16"} if backend == "vllm" and tuple(capability) < (8, 9) else {}
    if backend == "decider":
        common = {"OPENJEV_TENSOR_PARALLEL": "1", "OPENJEV_DECIDER_MAX_TOKENS": "32768",
                  # a 32k-token prefill fails on fragmentation without expandable segments
                  "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        if large:
            # vLLM has no int8 kernels on sm_120, and FP8 is as accurate as bf16 there and faster
            return {**common, "OPENJEV_DECIDER_MODEL": "/models/pplx-decider-v1.3-FP8",
                    "OPENJEV_MAX_NUM_SEQS": "16", "OPENJEV_GPU_UTIL": share(DECIDER_SHARE_GIB, total_gib)}
        # the full-attention layers keep no KV cache, and 0.8 GB holds 8 sequences' Gated DeltaNet
        # state; vLLM's own sizing at 32k leaves none and refuses to start
        return {**common, "OPENJEV_DECIDER_MODEL": "razorback16/pplx-decider-v1.3-W4A16-GPTQ",
                "OPENJEV_MAX_NUM_SEQS": "8", "OPENJEV_GPU_UTIL": "0.96",
                "OPENJEV_KV_CACHE_BYTES": "800000000"}
    if backend == "vllm":
        out = ({"OPENJEV_MAX_MODEL_LEN": "65536", "OPENJEV_MAX_NUM_SEQS": "32",
                "OPENJEV_GPU_UTIL": share(DIFFUSIONGEMMA_SHARE_GIB, total_gib)} if large else
               # prompt logprobs a quarter as many tokens at a time as vLLM's 1,024 (1 GiB of
               # logits) leave room for a KV cache at 32,768 tokens
               {"OPENJEV_MAX_MODEL_LEN": "32768", "OPENJEV_MAX_NUM_SEQS": "32", "OPENJEV_GPU_UTIL": "0.93",
                "OPENJEV_PROMPT_LOGPROB_CHUNK": "256"})
        if tuple(capability) < (8, 9):
            out["OPENJEV_KV_CACHE_DTYPE"] = "bfloat16"
        return out
    if backend == "d1" and n_gpus > 1:
        return {"OPENJEV_DEVICE": ",".join(f"cuda:{i}" for i in range(n_gpus))}
    return {}


def need_gib(backend, env, total_gib, n_gpus=1):
    """The GPU memory the model will ask for at start, per GPU."""
    if backend in D1_GIB:
        cap = float(env.get("OPENJEV_D1_GPU_MEMORY") or 0)
        return cap or (D1_GIB[backend] / (n_gpus if backend == "d1" else 1))
    # the entrypoint's and Settings' default when nothing sets it
    return float(env.get("OPENJEV_GPU_UTIL") or (0.85 if backend == "decider" else 0.9)) * total_gib


def misfit(backend, env, gpu, free_gib, total_gib, n_gpus=1):
    """A message when the model doesn't fit the memory free on its GPU, else None."""
    need = need_gib(backend, env, total_gib, n_gpus)
    if free_gib + 0.25 >= need:
        return None
    knob = "OPENJEV_D1_GPU_MEMORY" if backend in D1_GIB else "OPENJEV_GPU_UTIL"
    where = env.get("CUDA_VISIBLE_DEVICES", "")
    return (f"openjev: {MODEL[backend]} needs {need:.1f} GiB on its GPU ({gpu}"
            f"{', GPU ' + where if where else ''}), and {free_gib:.1f} of its {total_gib:.1f} GiB are free: "
            f"another model is using the rest. Give it a GPU of its own ({GPU_VAR[backend]} in .env), "
            f"or a smaller {knob} for it in docker-compose.override.yml.")


def main(env=os.environ):
    backend = env.get("OPENJEV_BACKEND", "vllm")
    backend = BACKEND.get(backend, backend)
    if backend not in MODEL or env.get("OPENJEV_SIZING", "1") == "0":
        return 0
    import torch
    if not torch.cuda.is_available():
        return 0
    n = torch.cuda.device_count()
    free, total = torch.cuda.mem_get_info(0)
    free_gib, total_gib = free / 2**30, total / 2**30
    capability = min(torch.cuda.get_device_capability(i) for i in range(n))
    gpu = torch.cuda.get_device_name(0)
    tp = tensor_parallel(backend, env)
    filled = {k: v for k, v in defaults(backend, total_gib, capability, n, tp).items() if not env.get(k)}
    effective = {**env, **filled}
    if filled:
        print(f"openjev: {MODEL[backend]} on {gpu} ({total_gib:.1f} GiB, sm_{capability[0]}{capability[1]}"
              f"{f', {n} GPUs' if n > 1 else ''}): " + " ".join(f"{k}={v}" for k, v in filled.items()),
              file=sys.stderr)
    if message := misfit(backend, effective, gpu, free_gib, total_gib, n):
        print(message, file=sys.stderr)
        return 1
    for k, v in filled.items():
        print(f"export {k}={shlex.quote(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
