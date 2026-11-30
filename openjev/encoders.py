"""Other System One models: Laya, Verdict, CLM, JevK5 and Clef, one per container.

Selected with OPENJEV_BACKEND=laya, verdict, clm, jevk5, clef or clef-flash. Laya and Verdict read the
questions of a request in batched forward passes of a bidirectional encoder and
a classification head, one sequence per question; CLM scores each option against
the state with contrastive heads; JevK5 reads its answer letters' logits; Clef scores
all the options of all the questions in one forward pass. Either way an
answer is a distribution over the caller's options exactly as with DiffusionGemma. The API layer, the error contract and
the answer shapes are shared with the vLLM backend; only the read differs.

- laya-1.0: Laya by Nandakishor M / Convai Innovations
  (github.com/NandhaKishorM/laya), checkpoint convaiinnovations/laya-typed-decisions
  (ModernBERT-large, 421M, Apache-2.0), through the `laya` package. Its system_one already takes Jev's
  questions; its answers are reshaped here to Jev's exact shapes.
- verdict-1.4: Verdict by Heman10x, checkpoint heman10x/rlcd-modernbert-151m (ModernBERT-base + GLiClass, 151M,
  Apache-2.0). The prompt format and the per-option-count temperatures follow
  core/formatting.py and core/engine_encoder.py of
  github.com/Heman10x-NGU/Verdict-open-jev (v1.4 inference). That package is
  not installed: it ships top-level `openjev` and `core` packages.
- clm-v0.1: CLM by Contrastive-LM (github.com/Contrastive-LM/CLM, Apache-2.0),
  checkpoint Contrastive-LM/CLM-v0.1-8B: a state head and an action head (MLPs
  to 512-d) over the last-token embeddings of a frozen Qwen3-8B. The embeddings
  come from vLLM's pooling runner in the same container; the heads, the prompt
  layout and the scoring are the `contrastive-lm` package's own.
- jevk5-0.3: JevK5 by Alibi Serikbay (github.com/allebee/jevk5, Apache-2.0),
  checkpoint alibiserikbay/JevK5 (v0.3): Qwen3.5-4B with a merged, distilled LoRA. A
  question's options are lettered A-P in a JSON prompt, and the answer is a
  softmax over those letters' next-token logits under one calibration temperature
  (SemIf's readout). vLLM in the same container returns the letters' logprobs;
  the prompt and the reading of more than 16 options are the `jevk5` package's own.
- clef-1.0, clef-flash-1.0: Clef and Clef-flash by Cloudflare (huggingface.co/Cloudflare/clef
  and clef-flash, Apache-2.0): Qwen3.8-27B or Qwen3.5-9B and a joint schema head over the
  final hidden states that scores every option of every question at once. Here mixed
  NVFP4/FP8 quantizations (simonlehmann/clef-NVFP4, alpha-x-ai/clef-flash-NVFP4), on vLLM in
  this process (openjev.clef_vllm). The prompt layout and the head are Cloudflare's
  joint_schema_model.py, shipped with the weights. Clef takes images.

Apart from Clef's images, none of these models has images, denoise steps, noise draws or a thought, so those
request options are refused with a 400. torch, gliclass, laya, clm,
jevk5 and vllm are imported lazily so each image needs only its own.
"""
import asyncio
import base64
import io
import json
import logging
import math
import os
import pathlib
import re
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from .engine import Overloaded, SchemaError, Upstream, model_ns, text_of, to_answer

log = logging.getLogger("openjev")


WARMUP_QUESTIONS = {"c": {"type": "choice", "instructions": "x", "criteria": {"a": None, "b": None}},
                    "s": {"type": "score", "instructions": "x", "criteria": ["low", "high"]},
                    "n": {"type": "noul", "instructions": "x"}}


class EncoderEngine:
    """The Engine contract (decide, close) for an in-process encoder. The model
    lives on one thread, from loading on; a request is one call on it."""

    model_name = ""
    max_choices = 255  # Jev's limit, as for DiffusionGemma
    workers = 1  # threads that read; one for a model that runs in this process
    takes_images = False

    def __init__(self, settings):
        self.s = settings
        self.waiting = 0
        self.pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix=f"openjev-{self.model_name}")
        self.pool.submit(self.load).result()
        if self.s.warmup:
            # the first read compiles Triton launchers (about a second); do it before /health is up
            qs, _ = self.build_schema(WARMUP_QUESTIONS)
            self.pool.submit(self.read, "warmup", qs).result()

    async def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def load(self):
        raise NotImplementedError

    def read(self, state, qs):
        """[probabilities per question, in the caller's option order], input tokens.
        Runs on the model's thread. Questions are read in batches of at most
        OPENJEV_ENCODER_BATCH, because every question is a full-length sequence
        and a shared GPU has little room: Laya moves itself to the CPU for good
        after one CUDA out-of-memory error."""
        n = self.s.encoder_batch
        probs, tokens = [], 0
        for i in range(0, len(qs), n):
            p, t = self.read_batch(state, qs[i:i + n])
            probs += p
            tokens += t
        return probs, tokens

    def read_batch(self, state, qs):
        raise NotImplementedError

    def build_schema(self, questions):
        """The questions to read, and the answers that need no read: a choice with
        one option or a score with one level, as in Engine.build_schema."""
        qs, forced = [], {}
        for qid, q in questions.items():
            loc = ("body", "questions", qid, "criteria")
            kind, crit = q["type"], q.get("criteria")
            if kind == "noul":
                crit = crit or {}
                choices = [("yes", text_of(crit.get("true"))), ("no", text_of(crit.get("false")))]
            elif kind == "choice":
                if not crit:
                    raise SchemaError(f"Choice question must have at least one choice: {qid}", loc)
                if len(crit) == 1:
                    only = next(iter(crit))
                    forced[qid] = {"type": "choice", "choice": only, "probabilities": {only: 1.0}, "confidence": 1.0}
                    continue
                if len(crit) > self.max_choices:
                    raise SchemaError(f"Too many choices. Must have at most {self.max_choices} choices.", loc)
                choices = [(name, text_of(desc)) for name, desc in crit.items()]
            elif kind == "score":
                if len(crit) > 10:
                    raise SchemaError("Too many score levels. Must have at most 10 levels.", loc)
                if len(crit) == 1:
                    forced[qid] = {"type": "score", "score": 0.0, "legend": {"0": crit[0]},
                                   "probabilities": {"0": 1.0}, "confidence": 1.0}
                    continue
                choices = [(str(i), text_of(c)) for i, c in enumerate(crit)]
            else:
                raise SchemaError(f"unknown question type {kind!r}", ("body", "questions", qid, "type"))
            # raw_instructions: CLM and JevK5 render an object themselves, not as text_of's JSON
            qs.append({"key": qid, "type": kind, "instructions": text_of(q.get("instructions")),
                       "raw_instructions": q.get("instructions"), "criteria": crit, "choices": choices,
                       "legend": list(crit) if kind == "score" else None})
        return qs, forced

    async def read_async(self, state, qs, images=None):
        return await asyncio.get_running_loop().run_in_executor(self.pool, self.read, state, qs)

    async def decide(self, questions, state, seed, images=None, options=None):
        """Engine.decide's contract. ``seed`` is unused: a read is deterministic."""
        opts = options or {}
        unsupported = [("images", bool(images) and not self.takes_images), ("steps", (opts.get("steps") or 1) > 1),
                       ("samples", (opts.get("samples") or 1) > 1), ("think", bool(opts.get("think"))),
                       ("sequential", bool(opts.get("sequential")))]
        for field, used in unsupported:
            if used:
                raise SchemaError(f"{self.model_name} does not support {field}", ("body", field))
        if self.waiting >= self.s.max_queue:
            raise Overloaded(f"{self.model_name} is at capacity. Retry shortly.")
        qs, forced = self.build_schema(questions)
        self.waiting += 1
        started = time.perf_counter_ns()
        try:
            probs, tokens = await self.read_async(state, qs, images) if qs else ([], 0)
        finally:
            self.waiting -= 1
            # the model= part of the Server-Timing header, as Engine records it
            spent = model_ns.get()
            if spent is not None and qs:
                spent[0] += time.perf_counter_ns() - started
        answers = dict(forced)
        for q, p in zip(qs, probs):
            answers[q["key"]] = to_answer(q, p)
        return {k: answers[k] for k in questions}, tokens, 0


class LayaEngine(EncoderEngine):
    model_name = "laya-1.0"

    def load(self):
        import laya
        import torch

        # laya sends an empty HF_TOKEN as "Authorization: Bearer ", which httpx refuses;
        # compose files pass HF_TOKEN through even when it is not set
        if not os.environ.get("HF_TOKEN"):
            os.environ.pop("HF_TOKEN", None)
        # Loaded on the CPU and moved by hand: laya would put its fp32 weights on the GPU,
        # and it falls back to the CPU instead of failing when it cannot use the GPU.
        self.agent = laya.load(self.s.laya_model, device="cpu")
        self.device = self.agent.device
        target = encoder_device(self.s)
        if target.type == "cuda":
            dtype = gpu_dtype(torch, target)
            model = self.agent.model.to(dtype)
            model.act_head.float()  # it takes fp32 features; its output is not used
            self.agent.model = model.to(target).eval()
            # system_one runs under autocast in this dtype on a GPU
            self.agent.device = self.device = target
            self.agent.dtype = dtype

    def read_batch(self, state, qs):
        # instructions go as text: laya would send a missing one to the model as "null"
        questions = {str(i): {"type": q["type"], "instructions": q["instructions"], "criteria": q["criteria"]}
                     for i, q in enumerate(qs)}
        try:
            out = self.agent.system_one(state, questions)
        except ValueError:  # the options overflow the head's token budget
            raise SchemaError(f"Too many choices for {self.model_name}: a question's options must fit in "
                              f"{self.agent.cfg.get('head_max_len')} tokens.") from None
        if self.agent.device != self.device:
            # A CUDA out-of-memory error moved the model to the CPU for good. Exit, so the
            # container restarts on the GPU instead of serving slowly with no error.
            log.error("laya moved from %s to %s after a GPU error; exiting", self.device, self.agent.device)
            os._exit(3)
        probs = []
        for i, q in enumerate(qs):
            a = out["answers"][str(i)]
            if q["type"] == "noul":
                p = [a["noul"], 1.0 - a["noul"]]
            else:
                p = list(a["probabilities"].values())
                z = sum(p)  # laya rounds each to 4 places
                p = [v / z for v in p]
            probs.append(p)
        return probs, out["usage"]["input_tokens"]


def encoder_device(settings):
    import torch

    return torch.device(settings.device or ("cuda" if torch.cuda.is_available() else "cpu"))


def gpu_dtype(torch, device):
    """bf16 weights on a GPU: half the memory of fp32, and the answers match fp32's
    to within about 0.02 in probability. fp16 where bf16 is missing (before Ampere)."""
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


# Verdict's prompt contract (core/formatting.py)
LABEL_MARKER, SEP_MARKER = "<<LABEL>>", "<<SEP>>"
ABSTAIN = "insufficient evidence"
VERDICT_MAX_LEN = 512  # the weights were trained on short states; v1.4 cut 1024 to 512


def verdict_prompt(q, context):
    """Verdict's model input for one question: the label prefix, then the text. Every
    question gets an "insufficient evidence" option as its last label."""
    ins = q["instructions"]
    if q["type"] == "noul":
        labels = [f"true: {ins}", f"false: not {ins}"]
        text = f"Context:\n{context}\n\nEvaluate proposition: {ins}"
    else:
        if q["type"] == "choice":
            labels = [f"It is {desc or name}" for name, desc in q["choices"]]
        else:
            labels = [f"{desc} (Value: {float(i)})" for i, (_, desc) in enumerate(q["choices"])]
        text = f"Question: {ins}\n\nContext:\n{context}" if ins else context
    labels.append(ABSTAIN)
    return "".join(LABEL_MARKER + label for label in labels) + SEP_MARKER + text, len(labels)


class VerdictEngine(EncoderEngine):
    model_name = "verdict-1.4"
    max_choices = 24  # the head has 25 logits, the last kept for "insufficient evidence"

    def load(self):
        import torch
        from gliclass import GLiClassModel
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        self.torch = torch
        self.device = encoder_device(self.s)
        model = GLiClassModel.from_pretrained(self.s.verdict_model)
        if self.device.type == "cuda":
            model = model.to(gpu_dtype(torch, self.device))
        self.model = model.to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(self.s.verdict_model)
        path = self.s.verdict_model
        cal_file = (os.path.join(path, "calibrator.json") if os.path.isdir(path)
                    else hf_hub_download(path, "calibrator.json"))
        with open(cal_file) as f:
            cal = json.load(f)
        self.temperature = float(cal["temperature"])
        self.per_k = {int(k): float(v) for k, v in cal.get("per_k", {}).items()}

    def read_batch(self, state, qs):
        torch = self.torch
        context = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        prompts, ks = zip(*(verdict_prompt(q, context) for q in qs))
        batch = self.tok(list(prompts), padding=True, truncation=True, max_length=VERDICT_MAX_LEN,
                         return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.model(**batch).logits.float().cpu()
        probs = []
        for row, k in zip(logits, ks):
            z = row[:k] / self.per_k.get(k, self.temperature)
            p = torch.softmax(z, -1)[:-1]
            # Jev's distribution is over the caller's options: the abstention mass is dropped
            p = (p / p.sum()).tolist()
            probs.append(p if math.isfinite(sum(p)) else [1.0 / (k - 1)] * (k - 1))
        return probs, int(batch["attention_mask"].sum())


def _left_truncating_embedder():
    import requests
    from clm.embedder import Embedder

    class LeftTruncating(requests.Session):
        def post(self, url, json=None, **kw):
            return super().post(url, json=dict(json, truncation_side="left"), **kw)

    class LeftTruncatingEmbedder(Embedder):
        """clm's embedder, keeping the end of a long text rather than its start. The state
        head reads context first and the question last, so right truncation (vLLM's
        default) would cut the question off. Contrastive-LM/CLM PR #6 makes the same fix.
        Its connection pool fits every reading thread."""

        def __init__(self, workers, **kw):
            super().__init__(**kw)
            self.session = LeftTruncating()
            adapter = requests.adapters.HTTPAdapter(pool_maxsize=workers)
            self.session.mount("http://", adapter)
            self.session.mount("https://", adapter)

    return LeftTruncatingEmbedder


class ClmEngine(EncoderEngine):
    model_name = "clm-v0.1"

    def __init__(self, settings):
        # The model is the vLLM server; a thread only waits on it, so many read at once
        # and vLLM batches their embeddings together.
        self.workers = settings.clm_workers
        super().__init__(settings)

    def load(self):
        from clm.engine import Engine
        from clm.heads import HF_FILE

        head = self.s.clm_head
        if not os.path.isfile(head):
            from huggingface_hub import hf_hub_download

            head = hf_hub_download(head, HF_FILE)
        device = str(encoder_device(self.s))
        embedder = _left_truncating_embedder()(
            self.workers, url=f"{self.s.upstream}/v1/embeddings", model=self.s.upstream_model,
            max_tokens=self.s.clm_max_tokens, batch=1024, cache_size=self.s.clm_embed_cache)
        self.clm = Engine(embedder=embedder, checkpoint=head, device=device, action_cache=self.s.clm_cache)

    def read(self, state, qs):
        """One call for all of a request's questions, so their texts reach vLLM as one batch."""
        from clm.embedder import EmbedderError

        questions = {str(i): {"type": q["type"], "instructions": q["raw_instructions"], "criteria": q["criteria"]}
                     for i, q in enumerate(qs)}
        try:
            out = self.clm.answer(state, questions)
        except EmbedderError as e:
            # vLLM unreachable or failing: a 503, as for the vLLM backend
            raise httpx.TransportError(str(e)) from e
        probs = []
        for i, q in enumerate(qs):
            a = out["answers"][str(i)]
            # clm keeps the caller's option order, as we do; a noul answer is P(true), our first option
            probs.append([a["noul"], 1.0 - a["noul"]] if q["type"] == "noul" else list(a["probabilities"].values()))
        return probs, out["usage"]["input_tokens"]


class JevK5Engine(EncoderEngine):
    model_name = "jevk5-0.3"

    def __init__(self, settings):
        # As for CLM, the model is the vLLM server. The questions of one request are read at
        # once, on a second pool, so its reading threads never wait on each other.
        self.workers = settings.jevk5_workers
        self.fanout = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="openjev-jevk5-read")
        super().__init__(settings)

    async def close(self):
        await super().close()
        self.fanout.shutdown(wait=True, cancel_futures=True)

    def load(self):
        from jevk5.prompt import LETTERS

        self.http = httpx.Client(base_url=self.s.upstream, timeout=httpx.Timeout(300.0, connect=5.0),
                                 limits=httpx.Limits(max_connections=self.workers))
        config = jevk5_config(self.s.jevk5_model)
        self.temperature = float(config["temperature"])
        # the sharpening of a knockout over more than 16 options; jevk5's own default without it
        self.knockout_temperature = config.get("knockout_temperature")
        # Each answer letter must be one token, as jevk5's own runtime checks
        ids = [self._post("/tokenize", {"model": self.s.upstream_model, "prompt": letter,
                                        "add_special_tokens": False})["tokens"] for letter in LETTERS]
        if any(len(t) != 1 for t in ids):
            raise ValueError(f"every answer letter must be one token, got {ids}")
        self.letter_ids = [t[0] for t in ids]

    def _post(self, path, body):
        r = self.http.post(path, json=body)
        if 400 <= r.status_code < 500:
            try:
                msg = r.json().get("error", {}).get("message") or r.text
            except ValueError:
                msg = r.text
            raise Upstream(str(msg)[:500])  # a state over the model's 16,384 tokens, say
        r.raise_for_status()
        return r.json()

    def letter_logprobs(self, prompt, count):
        """The first ``count`` letters' logprobs at the answer position, and the prompt's tokens.
        A softmax over them is a softmax over their logits: the full vocabulary's normaliser
        cancels, as jevk5's llama.cpp client notes."""
        ids = self.letter_ids[:count]
        d = self._post("/v1/completions", {
            "model": self.s.upstream_model, "prompt": prompt, "add_special_tokens": False,
            "max_tokens": 1, "temperature": 0, "logprobs": 1, "logprob_token_ids": ids,
            "return_tokens_as_token_ids": True})
        top = {int(k.split(":")[1]): v for k, v in d["choices"][0]["logprobs"]["top_logprobs"][0].items()}
        return [top[i] for i in ids], d["usage"]["prompt_tokens"]

    def read_question(self, state, q):
        from jevk5.prompt import decision_options, prompt_text, spread

        question = {"type": q["type"], "instructions": q["raw_instructions"], "criteria": q["criteria"]}
        options = decision_options(question)
        tokens = 0

        def read(texts):
            nonlocal tokens
            logprobs, n = self.letter_logprobs(prompt_text(state, question["instructions"], texts), len(texts))
            tokens += n
            top = max(logprobs)
            w = [math.exp((v - top) / self.temperature) for v in logprobs]
            return [v / sum(w) for v in w]

        # more than 16 options take several passes, combined as jevk5 combines them
        return spread(read, [text for _, text in options], "knockout", self.knockout_temperature), tokens

    def read(self, state, qs):
        """[probabilities per question, in the caller's option order], input tokens. jevk5 keeps
        the caller's order: noul is (true, false), P(yes) first as ours; choice and score follow
        the criteria."""
        out = list(self.fanout.map(lambda q: self.read_question(state, q), qs))
        return [p for p, _ in out], sum(t for _, t in out)


def jevk5_config(model):
    """jevk5_config.json, stored with the weights: the calibration temperature, and the knockout's
    (1.22 and 0.93 for JevK5 v0.3)."""
    path = os.path.join(model, "jevk5_config.json")
    if not os.path.isfile(path):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model, "jevk5_config.json")
    with open(path) as f:
        return json.load(f)


# The default checkpoints, mixed NVFP4/FP8 quantizations checked against the bf16 release on text
# and on photos, at the revisions this code was checked against. They keep the vision tower and
# lm_head, which the head reads, in bf16.
CLEF_CHECKPOINTS = {"simonlehmann/clef-NVFP4": "817ac58ad358f42489980ead62f8bf7cafc628c2",
                    "alpha-x-ai/clef-flash-NVFP4": "e676d8e6e14f5ee74830d33fa1fad643d8f53acf"}


class ClefEngine(EncoderEngine):
    """Clef on vLLM in this process (openjev.clef_vllm): the head needs each request's question
    and option spans, which vLLM's HTTP pooling API cannot carry. vLLM batches concurrent
    requests itself, so a request is a coroutine, not a job on the reading thread."""

    model_name = "clef-1.0"
    checkpoint = "simonlehmann/clef-NVFP4"
    takes_images = True

    def __init__(self, settings):
        self.s = settings
        self.waiting = 0
        self.engine = None

    async def start(self):
        """Load the weights and start vLLM; then warm up, before /health is up."""
        from transformers import AutoProcessor
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        from .clef_plugin import ARCHITECTURE
        from .clef_vllm import release_module

        model = self.s.clef_model or self.checkpoint
        path = model
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = await asyncio.to_thread(snapshot_download, model, revision=CLEF_CHECKPOINTS.get(model))
        self.jsm = release_module(pathlib.Path(path))
        self.processor = AutoProcessor.from_pretrained(path)
        self.tok = self.processor.tokenizer
        self.pad_ids = frozenset(self.tok.convert_tokens_to_ids(t) for t in ("<|image_pad|>", "<|video_pad|>"))
        # Prefix caching off: the head needs every token's hidden state, which a cache hit skips.
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=path, hf_overrides={"architectures": [ARCHITECTURE]}, runner="pooling",
            enable_prefix_caching=False, limit_mm_per_prompt={"image": self.s.max_images, "video": 0},
            max_model_len=self.s.clef_max_tokens, max_num_seqs=self.s.clef_max_num_seqs,
            gpu_memory_utilization=self.s.clef_gpu_util, disable_log_stats=True))
        if self.s.warmup:
            qs, _ = self.build_schema(WARMUP_QUESTIONS)
            await self.read_async("warmup", qs)

    async def close(self):
        if self.engine is not None:
            self.engine.shutdown()

    async def read_async(self, state, qs, images=None):
        """[probabilities per question, in the caller's option order], input tokens. All of a
        request's questions are one prompt and one pass: the head reads them jointly. They keep
        the caller's ids, which the prompt shows, and the instructions as given. Images come
        before the state. A state too long is cut at its end (Cloudflare's encode_record)."""
        from vllm import PoolingParams

        from .clef_plugin import TASK, schema_layout, vllm_prompt

        record = {"state": state,
                  "questions": {q["key"]: {"type": q["type"], "instructions": q["raw_instructions"],
                                           "criteria": q["criteria"]} for q in qs}}
        if images:
            record["images"] = [decode_image(part) for part in images]
        try:
            enc = await asyncio.to_thread(self.jsm.encode_record, self.tok, record, self.s.clef_max_tokens,
                                          processor=self.processor)
        except ValueError as e:  # the questions and images alone overflow the context
            raise SchemaError(f"{self.model_name}: {e}") from None
        params = PoolingParams(task=TASK, extra_kwargs={"clef_questions": schema_layout(enc),
                                                        "clef_length": len(enc.input_ids)})
        final = None
        async for out in self.engine.encode(vllm_prompt(enc.input_ids, self.pad_ids, record.get("images")),
                                            params, f"clef-{os.urandom(8).hex()}"):
            final = out
        flat = final.outputs.data.float().cpu()
        if flat.numel() != sum(len(eq.option_ids) for eq in enc.questions):
            raise RuntimeError(f"{self.model_name}: vLLM's image tokens did not line up with Clef's")
        probs, at = [], 0
        for q, eq in zip(qs, enc.questions):
            n = len(eq.option_ids)
            p = dict(zip(eq.option_ids, flat[at:at + n].softmax(-1).tolist()))
            at += n
            # Clef orders a choice's options by name; ours keep the caller's order, P(true) first for noul
            names = ("true", "false") if q["type"] == "noul" else [str(name) for name, _ in q["choices"]]
            probs.append([p[name] for name in names])
        return probs, len(enc.input_ids)


class ClefFlashEngine(ClefEngine):
    model_name = "clef-flash-1.0"
    checkpoint = "alpha-x-ai/clef-flash-NVFP4"


# The revision this code was checked against Perplexity's own runtime (pplx_decider).
DECIDER_CHECKPOINTS = {"perplexity-ai/pplx-decider-v1.3": "1e8da83870a39a7213293b152d895c69ca8182e1"}


def decider_protocol(model_dir):
    """The checkpoint's own pplx_decider.protocol: the prompt layout and the answer codes. It is
    imported without the package's __init__, which loads the reference model and its pins."""
    import importlib
    import sys
    import types

    name = "openjev_pplx_decider"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(pathlib.Path(model_dir) / "source" / "src" / "pplx_decider")]
        sys.modules[name] = package
    return importlib.import_module(f"{name}.protocol")


class DeciderEngine(ClefEngine):
    """OpenJev 1.0: Perplexity's pplx-decider-v1.3 on vLLM in this process, as vLLM's
    D3ForSequenceClassification (openjev.decider_plugin). OPENJEV_DECIDER_MODE picks Perplexity's
    question layout:

    - isolated (default), their training layout: one sequence, the state read once for all the
      questions (openjev.decider_isolated). N questions cost about one read instead of N (2-8x
      faster on the desktop's 3090s); the state attends to every question, so about 2-4% of
      multi-question top answers differ from separate mode. One question is the same in both.
    - separate, the one their scores were measured in: every question is its own sequence (the
      images, the state, then that question), so an answer never depends on the other
      questions. vLLM runs a request's sequences side by side.

    The prompts are the checkpoint's own protocol.py; the readout's logits, over the question's
    options only, go through the checkpoint's calibrated temperature."""

    model_name = "openjev-1.0"
    checkpoint = "perplexity-ai/pplx-decider-v1.3"

    async def start(self):
        from transformers import AutoProcessor
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        from .decider_plugin import accept_format_2

        accept_format_2()
        if self.s.decider_mode not in ("separate", "isolated"):
            raise ValueError(f"OPENJEV_DECIDER_MODE must be separate or isolated, not {self.s.decider_mode!r}")
        model = self.s.decider_model or self.checkpoint
        path = model
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = await asyncio.to_thread(snapshot_download, model, revision=DECIDER_CHECKPOINTS.get(model))
        config = json.loads((pathlib.Path(path) / "decision_config.json").read_text())
        self.temperature = float(config["temperature"])
        self.proto = decider_protocol(path)
        processor = AutoProcessor.from_pretrained(path)
        # as pplx_decider sizes images: 65,536 pixels up to the checkpoint's max_pixels (1.6 MP)
        processor.image_processor.size = {"shortest_edge": self.proto.MIN_PIXELS,
                                          "longest_edge": int(config.get("max_pixels") or self.proto.LEGACY_MAX_PIXELS)}
        self.encoder = self.proto.Encoder(processor, config["codes"])
        self.pad_ids = frozenset(processor.tokenizer.convert_tokens_to_ids(t) for t in ("<|image_pad|>", "<|video_pad|>"))
        if self.s.decider_mode == "isolated":
            # read by the plugin in vLLM's engine and worker processes, started below
            os.environ["OPENJEV_DECIDER_ISOLATED"] = "1"
            os.environ["OPENJEV_DECIDER_SEGMENT_IDS"] = f"{self.encoder.separator_id},{self.encoder.marker_id}"
        # decider_isolated patches FlashAttention's encoder path, so it must be the backend
        # (vLLM's default on Ampere, Ada and Blackwell workstation cards alike)
        backend = "FLASH_ATTN" if self.s.decider_mode == "isolated" else None
        # The full-attention layers read the whole sequence, so vLLM turns off chunked prefill and
        # prefix caching itself; a sequence is one prefill of at most max_model_len tokens.
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=path, runner="pooling", limit_mm_per_prompt={"image": self.s.max_images, "video": 0},
            max_model_len=self.s.decider_max_tokens, max_num_seqs=self.s.clef_max_num_seqs,
            tensor_parallel_size=self.s.tensor_parallel, gpu_memory_utilization=self.s.clef_gpu_util,
            kv_cache_memory_bytes=self.s.kv_cache_bytes, attention_backend=backend,
            disable_custom_all_reduce=not self.s.custom_all_reduce, disable_log_stats=True))
        if self.s.warmup:
            qs, _ = self.build_schema(WARMUP_QUESTIONS)
            await self.read_async("warmup", qs)

    async def read_async(self, state, qs, images=None):
        from vllm import PoolingParams

        from .clef_plugin import vllm_prompt

        request = {"state": state,
                   "questions": {q["key"]: {"type": q["type"], "instructions": q["raw_instructions"],
                                            "criteria": q["criteria"]} for q in qs}}
        if images:
            request["images"] = [decode_image(part) for part in images]
        try:
            plan = await asyncio.to_thread(self.encoder.plan, request, self.s.decider_max_tokens, self.s.decider_mode)
        except (self.proto.RequestError, self.proto.LengthError) as e:
            raise SchemaError(f"{self.model_name}: {e}") from None

        async def logits(enc):
            """The raw readout logits at each of the sequence's markers (the softmax is over a
            question's options only): one marker, the last token, in separate mode."""
            final = None
            prompt = vllm_prompt(enc.input_ids.tolist(), self.pad_ids, request.get("images"))
            task = "classify" if len(enc.keys) == 1 else "token_classify"
            async for out in self.engine.encode(prompt, PoolingParams(task=task, use_activation=False),
                                                f"decider-{os.urandom(8).hex()}"):
                final = out
            data = final.outputs.data.float().cpu()
            return [data] if task == "classify" else list(data[enc.markers])

        rows = {}
        for enc, found in zip(plan, await asyncio.gather(*(logits(enc) for enc in plan))):
            for key, count, row in zip(enc.keys, enc.counts, found):
                rows[key] = (count, row)
        probs = []
        for q in qs:
            count, row = rows[q["key"]]
            p = (row[:count] / self.temperature).softmax(-1).tolist()
            # Decider lists a noul's options false, true; ours put P(true) first
            probs.append(p[::-1] if q["type"] == "noul" else p)
        return probs, sum(enc.length for enc in plan)


# llama-server's 500 for a request longer than its micro-batch
TOO_LONG = re.compile(r"input \((\d+) tokens\) is too large.*?batch size: (\d+)")


class D1Engine(ClefEngine):
    """d1-2B by Liquid AI (d1-3B below) on llama.cpp's llama-server at OPENJEV_UPSTREAM, which reads d1's
    decisions itself (POST /v1/systemone, llama.cpp b11960 and newer): all of a request's
    questions in one pass over the state and the images. OpenJev checks the request with its own
    schema and errors, and passes the questions on as the caller wrote them."""

    model_name = "d1-2b"

    async def start(self):
        self.http = httpx.AsyncClient(base_url=self.s.upstream, timeout=httpx.Timeout(self.s.forward_timeout, connect=5.0))
        if self.s.warmup:
            qs, _ = self.build_schema(WARMUP_QUESTIONS)
            await self.read_async("warmup", qs)

    async def close(self):
        await self.http.aclose()

    async def read_async(self, state, qs, images=None):
        body = {"state": state,
                "questions": {q["key"]: {"type": q["type"], "instructions": q["raw_instructions"] or "",
                                         "criteria": q["criteria"]} for q in qs}}
        if images:
            body["images"] = [part["image_url"]["url"] for part in images]
        r = await self.http.post("/v1/systemone", json=body)
        too_long = r.status_code == 500 and TOO_LONG.search(r.text)
        if too_long:
            # llama.cpp reads a request in one micro-batch: over it is the request's fault, a 400
            raise SchemaError(f"The request is {too_long[1]} tokens, more than the {too_long[2]} "
                              f"{self.model_name} reads at once. Shorten the state or send fewer images.")
        if 400 <= r.status_code < 500:
            try:
                msg = r.json().get("error", {}).get("message") or r.text
            except ValueError:
                msg = r.text
            raise Upstream(str(msg)[:500])  # a state over the context, say
        r.raise_for_status()
        out = r.json()
        probs = []
        for q in qs:
            a = out["answers"][q["key"]]
            if q["type"] == "noul":
                probs.append([a["noul"], 1 - a["noul"]])
            else:  # a choice by option name, a score by level index, as Jev's answers are keyed
                probs.append([a["probabilities"][name] for name, _ in q["choices"]])
        return probs, out["usage"]["input_tokens"]


def decode_image(part):
    """A PIL image from an OpenAI-style image part (api.image_parts has checked its type and size)."""
    from PIL import Image

    data = part["image_url"]["url"].partition(",")[2]
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")  # a GIF reads as its first frame


class D13BEngine(D1Engine):
    """d1-3B by Liquid AI (on LFM2.5-VL-3B, 32,768 tokens), served like d1-2B."""

    model_name = "d1-3b"


ENGINES = {"laya": LayaEngine, "verdict": VerdictEngine, "clm": ClmEngine, "jevk5": JevK5Engine,
           "clef": ClefEngine, "clef-flash": ClefFlashEngine, "decider": DeciderEngine,
           "d1": D1Engine, "d1-3b": D13BEngine}
