"""Runtime settings, all from the environment."""
import os
from dataclasses import dataclass, field


def _env(name, default):
    return os.environ.get(name, default)


def _env_num(name, cast, default=None, minimum=None):
    """A numeric setting, or `default` when unset or empty.

    `int(os.environ[...])` raises a ValueError naming only the offending text,
    at import time, so one mistyped variable fails the whole service with a
    message that does not say which variable was wrong. Naming it costs a line.

    `None` means unset, and is distinct from a valid `0`: a cache limit of 0
    disables MLX's buffer cache, which is a real choice and not the same as
    leaving the limit alone.
    """
    raw = _env(name, "")
    if raw == "":
        return default
    try:
        value = cast(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a {cast.__name__}") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"{name}={value} is below the minimum of {minimum}")
    return value


@dataclass(frozen=True)
class Settings:
    upstream: str = field(default_factory=lambda: _env("OPENJEV_UPSTREAM", "http://127.0.0.1:8000"))
    upstream_model: str = field(default_factory=lambda: _env("OPENJEV_UPSTREAM_MODEL", "dgemma"))
    tokenizer: str = field(default_factory=lambda: _env("OPENJEV_TOKENIZER", "nvidia/diffusiongemma-26B-A4B-it-NVFP4"))
    # diffusiongemma is DiffusionGemma on vLLM, whose 0.7 name vllm still works;
    # d1-2b is d1-2B, whose backend is d1
    backend: str = field(default_factory=lambda: {"diffusiongemma": "vllm", "d1-2b": "d1"}.get(
        b := _env("OPENJEV_BACKEND", "vllm"), b))
    mlx_model: str = field(default_factory=lambda: _env("OPENJEV_MLX_MODEL", "mlx-community/diffusiongemma-26B-A4B-it-4bit"))
    mlx_max_prompt: int = field(default_factory=lambda: int(_env("OPENJEV_MLX_MAX_PROMPT", "32768")))
    # MLX buffer pool ceiling, in GB. Unset leaves MLX alone, whose own default
    # is the memory limit. 0 DISABLES the cache, which is the worst allocator
    # churn rather than the old behaviour - see mlx_backend.apply_mlx_settings.
    mlx_cache_limit_gb: float | None = field(
        default_factory=lambda: _env_num("OPENJEV_MLX_CACHE_LIMIT_GB", float, minimum=0))
    # Prefill cache size in ENTRIES. See mlx_backend.PROMPT_CACHE_TOKENS for why
    # entries as well as tokens: an entry costs KV cache, not prompt length.
    mlx_prompt_cache: int = field(
        default_factory=lambda: _env_num("OPENJEV_MLX_PROMPT_CACHE", int, default=12, minimum=0))
    canvas: int = field(default_factory=lambda: int(_env("OPENJEV_CANVAS", "64")))
    canvas_step: int = field(default_factory=lambda: int(_env("OPENJEV_CANVAS_STEP", "16")))
    max_inflight: int = field(default_factory=lambda: int(_env("OPENJEV_MAX_INFLIGHT", "64")))
    max_queue: int = field(default_factory=lambda: int(_env("OPENJEV_MAX_QUEUE", "512")))
    # How vLLM orders its waiting requests: priority (a request's priority field, lower first;
    # openjev.priority) or fcfs. docker/entrypoint.sh passes it to vllm serve, and the in-process
    # backends (Clef, the decider) to their engine; with fcfs OpenJev doesn't send priorities on.
    # A vLLM of your own (OPENJEV_UPSTREAM) is taken to be fcfs, vLLM's default, unless set.
    scheduling_policy: str = field(default_factory=lambda: _env(
        "OPENJEV_SCHEDULING_POLICY", "fcfs" if _env("OPENJEV_UPSTREAM", "") else "priority"))
    # Per-request bounds, so one body cannot fan out into unbounded work or memory.
    max_questions: int = field(default_factory=lambda: int(_env("OPENJEV_MAX_QUESTIONS", "256")))
    max_body_bytes: int = field(default_factory=lambda: int(_env("OPENJEV_MAX_BODY_BYTES", str(64 * 1024 * 1024))))
    # Seconds before a request passed through to another OpenJev container is a 503:
    # a heavy read (samples x groups, a long thought) can legitimately take minutes.
    forward_timeout: float = field(default_factory=lambda: float(_env("OPENJEV_FORWARD_TIMEOUT", "300")))
    # Optional auth. OPENJEV_API_KEY: clients send it as a Bearer token.
    # OPENJEV_ORIGIN_SECRET: a front proxy sends it as X-Origin-Secret.
    api_key: str = field(default_factory=lambda: _env("OPENJEV_API_KEY", ""))
    origin_secret: str = field(default_factory=lambda: _env("OPENJEV_ORIGIN_SECRET", ""))
    auto_threshold: float = field(default_factory=lambda: float(_env("OPENJEV_AUTO_THRESHOLD", "0.1")))
    auto_max: int = field(default_factory=lambda: int(_env("OPENJEV_AUTO_MAX", "4")))
    # vLLM's diffusion_constrained: each read scores only its label tokens, not the
    # whole vocabulary. Off by default: the logprobs come back normalized over the
    # labels, so a slot's entropy, and with it auto_threshold's re-reads, change meaning.
    constrained: bool = field(default_factory=lambda: _env("OPENJEV_CONSTRAINED", "0") == "1")
    max_images: int = field(default_factory=lambda: int(_env("OPENJEV_MAX_IMAGES", "8")))
    max_image_bytes: int = field(default_factory=lambda: int(_env("OPENJEV_MAX_IMAGE_BYTES", str(5 * 1024 * 1024))))
    # Kept small: generation denoises many blocks and must not crowd out System One reads.
    gen_max_inflight: int = field(default_factory=lambda: int(_env("OPENJEV_GEN_MAX_INFLIGHT", "8")))
    gen_max_queue: int = field(default_factory=lambda: int(_env("OPENJEV_GEN_MAX_QUEUE", "32")))
    gen_max_tokens: int = field(default_factory=lambda: int(_env("OPENJEV_GEN_MAX_TOKENS", "8192")))
    # The encoder backends (OPENJEV_BACKEND=laya, verdict, clm, jevk5, clef, clef-flash, decider, d1 or d1-3b). OPENJEV_DEVICE empty picks CUDA when present.
    laya_model: str = field(default_factory=lambda: _env("OPENJEV_LAYA_MODEL", "convaiinnovations/laya-typed-decisions"))
    verdict_model: str = field(default_factory=lambda: _env("OPENJEV_VERDICT_MODEL", "heman10x/rlcd-modernbert-151m"))
    device: str = field(default_factory=lambda: _env("OPENJEV_DEVICE", ""))
    encoder_batch: int = field(default_factory=lambda: int(_env("OPENJEV_ENCODER_BATCH", "16")))
    # CLM (OPENJEV_BACKEND=clm): its heads read Qwen3-8B embeddings from the vLLM server at OPENJEV_UPSTREAM.
    # OPENJEV_CLM_HEAD is a Hugging Face repo holding CLM_v0.1-8B.pt, or a local .pt file.
    clm_head: str = field(default_factory=lambda: _env("OPENJEV_CLM_HEAD", "Contrastive-LM/CLM-v0.1-8B"))
    clm_max_tokens: int = field(default_factory=lambda: int(_env("OPENJEV_CLM_MAX_TOKENS", "2048")))
    clm_workers: int = field(default_factory=lambda: int(_env("OPENJEV_CLM_WORKERS", "32")))
    clm_cache: str = field(default_factory=lambda: _env("OPENJEV_CLM_CACHE", "256MiB"))
    clm_embed_cache: int = field(default_factory=lambda: int(_env("OPENJEV_CLM_EMBED_CACHE", "20000")))
    # JevK5 (OPENJEV_BACKEND=jevk5): the weights the vLLM server at OPENJEV_UPSTREAM serves. Their
    # jevk5_config.json holds the calibration temperature.
    jevk5_model: str = field(default_factory=lambda: _env("OPENJEV_MODEL", "alibiserikbay/JevK5"))
    jevk5_workers: int = field(default_factory=lambda: int(_env("OPENJEV_JEVK5_WORKERS", "32")))
    # Clef (OPENJEV_BACKEND=clef or clef-flash) runs vLLM in this process. OPENJEV_CLEF_MODEL is a
    # Hugging Face repo or a local directory; empty is the backend's own checkpoint, at the
    # revision pinned in encoders.CLEF_CHECKPOINTS. GPU_UTIL and MAX_NUM_SEQS mean what they mean
    # to the entrypoint's vLLM.
    clef_model: str = field(default_factory=lambda: _env("OPENJEV_CLEF_MODEL", ""))
    clef_max_tokens: int = field(default_factory=lambda: int(_env("OPENJEV_CLEF_MAX_TOKENS", "16384")))
    clef_gpu_util: float = field(default_factory=lambda: float(_env("OPENJEV_GPU_UTIL", "0.85")))
    clef_max_num_seqs: int = field(default_factory=lambda: int(_env("OPENJEV_MAX_NUM_SEQS", "64")))
    # pplx-decider-v1.3 (OPENJEV_BACKEND=decider) runs vLLM in this process too, with the same GPU_UTIL
    # and MAX_NUM_SEQS. OPENJEV_DECIDER_MODEL is a Hugging Face repo or a local directory (a
    # quantization keeps the release's decision_config.json, joint_config.json and source/);
    # empty is pplx-decider-v1.3 at the revision in encoders.DECIDER_CHECKPOINTS. Perplexity
    # trained on sequences of up to 30,720 tokens. TENSOR_PARALLEL splits it over that many GPUs.
    decider_model: str = field(default_factory=lambda: _env("OPENJEV_DECIDER_MODEL", ""))
    decider_max_tokens: int = field(default_factory=lambda: int(_env("OPENJEV_DECIDER_MAX_TOKENS", "32768")))
    tensor_parallel: int = field(default_factory=lambda: int(_env("OPENJEV_TENSOR_PARALLEL", "1")))
    # isolated (default): the state read once for all of a request's questions (Perplexity's
    # training layout, decider_isolated), 2-8x faster for several questions; separate: each
    # question its own sequence (Perplexity's evaluated mode). See encoders.DeciderEngine.
    decider_mode: str = field(default_factory=lambda: _env("OPENJEV_DECIDER_MODE", "isolated"))
    # A fixed KV cache per GPU, in bytes, instead of vLLM sizing it from GPU_UTIL: for a GPU shared
    # with another server (d1 beside pplx-decider-v1.3 on two RTX 3090s). Empty: vLLM sizes it.
    kv_cache_bytes: int | None = field(default_factory=lambda: int(_env("OPENJEV_KV_CACHE_BYTES", "0")) or None)
    # NCCL for all of tensor parallelism's all-reduces. vLLM's custom all-reduce only takes small
    # messages (a long prefill's go to NCCL anyway) and can't run with expandable_segments:True,
    # which a 32k-token prefill beside another server needs against fragmentation.
    custom_all_reduce: bool = field(default_factory=lambda: _env("OPENJEV_CUSTOM_ALL_REDUCE", "1") == "1")
    # d1-2B and d1-3B (OPENJEV_BACKEND=d1 or d1-3b) on their own transformers code in this process (openjev.d1).
    # BATCH_TOKENS: the most tokens concurrent requests are read with in one call (and one forward);
    # WORKERS: threads preparing requests (tokenizer, picture processor) while another reads;
    # MAX_TOKENS: the longest request, 0 for the model's own (8,192 for d1-2B, 32,768 for d1-3B);
    # GPU_MEMORY: a cap in GiB, 0 for the warm-up's peak plus 0.25 GiB. COMPILE: warm compiles the
    # warm-up's shapes and reads any other eagerly; always compiles any other too (the request waits,
    # and the log names the shape); off runs eagerly. MODEL: other weights on the same code, a repo
    # or directory, a repo@revision (empty: the release at the revision in openjev.d1). The device
    # is OPENJEV_DEVICE: one (cuda:1), or two (cuda:0,cuda:1) to split d1-2B over both GPUs.
    d1_batch_tokens: int = field(default_factory=lambda: int(_env("OPENJEV_D1_BATCH_TOKENS", "8192")))
    d1_workers: int = field(default_factory=lambda: int(_env("OPENJEV_D1_WORKERS", "3")))
    d1_max_tokens: int = field(default_factory=lambda: int(_env("OPENJEV_D1_MAX_TOKENS", "0")))
    d1_gpu_memory: float = field(default_factory=lambda: float(_env("OPENJEV_D1_GPU_MEMORY", "0")))
    d1_compile: str = field(default_factory=lambda: _env("OPENJEV_D1_COMPILE", "warm"))
    d1_model: str = field(default_factory=lambda: _env("OPENJEV_D1_MODEL", ""))
    warmup: bool = field(default_factory=lambda: _env("OPENJEV_WARMUP", "1") != "0")
    # Other System One models served by other OpenJev containers: "name=url,name=url".
    # A request for one of them is passed through unchanged, so one origin serves all.
    model_routes: dict = field(default_factory=lambda: parse_routes(_env("OPENJEV_MODEL_ROUTES", "")))
    # The gateway (OPENJEV_BACKEND=gateway, openjev.gateway): the model containers it may find,
    # "url,url"; how often it asks each what it serves, in seconds; the model openjev-latest names
    # (empty: pplx-decider-v1.3, else diffusiongemma-26b, else the first found).
    gateway_backends: tuple = field(default_factory=lambda: tuple(
        u.strip().rstrip("/") for u in _env("OPENJEV_GATEWAY_BACKENDS", "").split(",") if u.strip()))
    gateway_refresh: float = field(default_factory=lambda: float(_env("OPENJEV_GATEWAY_REFRESH", "5")))
    default_model: str = field(default_factory=lambda: _env("OPENJEV_DEFAULT_MODEL", ""))

    def __post_init__(self):
        """Refuse values a bad environment would otherwise turn into 500s or hangs:
        canvas_step=0 divides by zero on the first read, and a semaphore built with
        0 never opens, so every request would wait out its timeout instead of a 529."""
        positive = ("canvas", "canvas_step", "max_inflight", "max_questions", "max_body_bytes",
                    "max_image_bytes", "gen_max_inflight", "gen_max_tokens", "mlx_max_prompt",
                    "encoder_batch", "clm_workers", "jevk5_workers", "clef_max_tokens", "clef_max_num_seqs", "decider_max_tokens",
                    "d1_batch_tokens", "d1_workers", "tensor_parallel", "forward_timeout", "gateway_refresh")
        for name in positive:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)!r} "
                                 f"(OPENJEV_{name.upper()})")
        if self.scheduling_policy not in ("priority", "fcfs"):
            raise ValueError(f"OPENJEV_SCHEDULING_POLICY is priority or fcfs, not {self.scheduling_policy!r}")
        if self.d1_compile not in ("warm", "always", "off"):
            raise ValueError(f"OPENJEV_D1_COMPILE is warm, always or off, not {self.d1_compile!r}")
        for name in ("max_queue", "gen_max_queue", "max_images"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative, got {getattr(self, name)!r} "
                                 f"(OPENJEV_{name.upper()})")


def parse_routes(text):
    routes = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        name, sep, url = part.partition("=")
        if not (sep and name.strip() and url.strip()):
            raise ValueError(f"OPENJEV_MODEL_ROUTES: {part!r} is not name=url")
        routes[name.strip()] = url.strip().rstrip("/")
    return routes


# DiffusionGemma's name, for its reads and its text generation alike
GEN_MODEL = MODEL_VERSION = "diffusiongemma-26b"
# Names a model went by before OpenJev 1.0. Requests may still use them; /v1/models lists the model
# under its own name only.
OLD_NAMES = {"openjev-0.1": MODEL_VERSION, "openjev-1.0": "pplx-decider-v1.3"}
MODEL_ALIASES = {"openjev-latest", MODEL_VERSION, "openjev-0.1"}
# accepted so TypeSafe's SDKs work unchanged (their default is jev-latest)
SDK_ALIASES = {"jev-latest", "jev-preview"}
MODELS = [
    {"name": "openjev-latest", "description": f"This server's default model. Currently {MODEL_VERSION}.",
     "release_date": "2026-09-18"},
    {"name": MODEL_VERSION, "description": "DiffusionGemma 26B-A4B by Google (Apache-2.0), NVFP4 weights "
                                           "(huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4): typed reads through "
                                           "vLLM's structured reads, and text generation at POST /v1/chat/completions. "
                                           "Text and images, 65,536 tokens.",
     "release_date": "2026-09-18"},
]

# The encoder backends each serve one model, under its own name. The models are other
# people's work; the descriptions credit them wherever the model list is shown.
ENCODER_MODELS = {
    "laya": {"name": "laya-1.0",
             "description": "Laya by Nandakishor M / Convai Innovations (github.com/NandhaKishorM/laya, Apache-2.0): "
                            "the laya-typed-decisions checkpoint, a ModernBERT-large encoder (421M) fine-tuned on "
                            "the typed-decisions workflows. Text only, 1,024 tokens.",
             "release_date": "2026-09-22"},
    "verdict": {"name": "verdict-1.4",
                "description": "Verdict by Heman10x (github.com/Heman10x-NGU/Verdict-open-jev, Apache-2.0): "
                               "rlcd-modernbert-151m, a ModernBERT-base + GLiClass encoder (151M) calibrated with "
                               "RLCD, with the v1.4 inference engine. Text only, 512 tokens, up to 24 choices.",
                "release_date": "2026-09-22"},
    "clm": {"name": "clm-v0.1",
            "description": "CLM v0.1 by Contrastive-LM (github.com/Contrastive-LM/CLM, Apache-2.0): state and action "
                           "projection heads over Qwen3-8B last-token embeddings, here with Qwen3-8B-FP8 on vLLM. "
                           "Text only, 2,048 tokens.",
            "release_date": "2026-09-24"},
    "jevk5": {"name": "jevk5-0.3",
              "description": "JevK5 v0.3 by Alibi Serikbay (github.com/allebee/jevk5, Apache-2.0): Qwen3.5-4B with a "
                             "LoRA distilled from Qwen3.6-27B and GPT-6 Luna, merged, read as a softmax over the answer letters' "
                             "logits (SemIf's readout), on vLLM. Text only, 16,384 tokens.",
              "release_date": "2026-09-25"},
    "clef": {"name": "clef-1.0",
             "description": "Clef by Cloudflare (huggingface.co/Cloudflare/clef, Apache-2.0): Qwen3.8-27B with a "
                            "joint schema head that scores every option of every question in one forward pass. "
                            "Here simonlehmann's NVFP4/FP8 quantization (simonlehmann/clef-NVFP4) on vLLM. Text and "
                            "images, 16,384 tokens.",
             "release_date": "2026-10-06"},
    "clef-flash": {"name": "clef-flash-1.0",
                   "description": "Clef-flash by Cloudflare (huggingface.co/Cloudflare/clef-flash, Apache-2.0): Clef "
                                  "on Qwen3.5-9B. Here alpha-x-ai's NVFP4/FP8 quantization "
                                  "(alpha-x-ai/clef-flash-NVFP4) on vLLM. Text and images, 16,384 tokens.",
                   "release_date": "2026-10-06"},
    "decider": {"name": "pplx-decider-v1.3",
                "description": "pplx-decider-v1.3 by Perplexity (huggingface.co/perplexity-ai/"
                               "pplx-decider-v1.3, Apache-2.0), Qwen3.8-27B with noncausal full attention and an "
                               "answer-code readout, on vLLM. The state is read once for all of a request's questions "
                               "(Perplexity's isolated layout). Text and images, 32,768 tokens.",
                "release_date": "2026-11-30"},
    "d1": {"name": "d1-2b",
           "description": "d1-2B by Liquid AI (huggingface.co/LiquidAI/d1-2B, LFM Open License v1.0): a 1.9B decision "
                          "model on LFM3-VL-2B that reads every question in one forward pass, on Liquid AI's own "
                          "transformers code. Text and images, 8,192 tokens.",
           "release_date": "2026-11-30"},
    "d1-3b": {"name": "d1-3b",
              "description": "d1-3B by Liquid AI (huggingface.co/LiquidAI/d1-3B, LFM Open License v1.0): a 3.1B decision "
                             "model on LFM2.5-VL-3B that reads every question in one forward pass, on Liquid AI's own "
                             "transformers code. Text and images, up to 32,768 tokens.",
              "release_date": "2026-11-30"},
}
# The backend that answers to openjev-latest besides its own name, when it runs
LATEST_BACKEND = "decider"


def old_names(name):
    return {old for old, new in OLD_NAMES.items() if new == name}


def served_models(backend):
    """(the model version a response names, the names a request may use, the /v1/models list)."""
    if backend == LATEST_BACKEND:
        m = ENCODER_MODELS[backend]
        latest = {"name": "openjev-latest", "description": f"This server's default model. Currently {m['name']}.",
                  "release_date": m["release_date"]}
        return m["name"], {m["name"], "openjev-latest"} | old_names(m["name"]) | SDK_ALIASES, [latest, m]
    if backend in ENCODER_MODELS:
        m = ENCODER_MODELS[backend]
        return m["name"], {m["name"]} | old_names(m["name"]) | SDK_ALIASES, [m]
    return MODEL_VERSION, MODEL_ALIASES | SDK_ALIASES, MODELS
