"""d1-2B and d1-3B by Liquid AI on their own transformers code, in this process (OPENJEV_BACKEND=d1 or d1-3b).

Each checkpoint ships its System One code (trust_remote_code): `system_one_batch` reads many requests, all of
a request's questions with its state in one pass. Around it, this module adds what serving needs, the same for
both models:

- Batching: concurrent requests are read in one call, up to OPENJEV_D1_BATCH_TOKENS (about 8k tokens; from
  about 1k tokens a forward is compute-bound, so a bigger batch only makes requests wait longer).
- Workers: OPENJEV_D1_WORKERS threads tokenize and run the picture processor at once (a picture is ~30 ms of
  CPU), and take turns at the forward: d1-2B swaps its attention mask in on the shared model for each forward
  (`state_attention`), so two forwards at once would read each other's masks.
- Compiled (torch.compile, layer by layer) and warmed up before /health is up: every shape a request can take
  (batch size, questions, pictures, the longest request) is compiled at startup, and a shape it missed is read
  uncompiled, so no request waits for a compile (OPENJEV_D1_COMPILE). TORCHINDUCTOR_CACHE_DIR keeps the
  kernels across restarts.
- A fixed GPU memory footprint: the longest request and the biggest batch run in the warm-up, and the
  allocator is then capped at that peak (plus 0.25 GiB, or at OPENJEV_D1_GPU_MEMORY GiB), so it never grows past what
  startup measured. A request over OPENJEV_D1_MAX_TOKENS is a 400 before any of it runs.
"""
import asyncio
import collections
import logging
import os
import sys
import threading
import time

from .encoders import EncoderEngine, decode_image
from .engine import Overloaded, SchemaError
from .priority import Admission

log = logging.getLogger("openjev")

GiB = 1 << 30


class TooLong(Exception):
    def __init__(self, tokens):
        super().__init__(tokens)
        self.tokens = tokens


def checkpoint(model, repo, revision):
    """OPENJEV_D1_MODEL as (repo, revision): empty for the release at its pinned revision; otherwise a
    local directory, a Hugging Face repo (its newest revision), or repo@revision."""
    if not model:
        return repo, revision
    if os.path.isdir(model):
        return model, None
    repo, _, revision = model.partition("@")
    return repo, revision or None


class D1Engine(EncoderEngine):
    """d1-2B (1.9B, LFM3-VL-2B): text and images, 8,192 tokens a request here."""

    model_name = "d1-2b"
    repo = "LiquidAI/d1-2B"
    revision = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
    max_tokens = 8192
    takes_images = True

    def __init__(self, settings):
        self.s = settings
        self.admission = Admission(settings.max_queue, Overloaded)
        self.model = None
        self.max_tokens = settings.d1_max_tokens or self.max_tokens
        self.pending = collections.deque()
        self.cv = threading.Condition()
        self.forward_lock = threading.Lock()

    async def start(self):
        await asyncio.to_thread(self._load)
        for i in range(self.s.d1_workers):
            threading.Thread(target=self._worker, daemon=True, name=f"openjev-{self.model_name}-{i}").start()

    async def close(self):
        pass  # daemon workers

    # ------------------------------------------------------------------ load

    def _load(self):
        import torch
        from transformers import AutoModel

        self.torch = torch
        started = time.time()
        repo, revision = checkpoint(self.s.d1_model, self.repo, self.revision)
        self.devices = []
        for name in (self.s.device or "cuda").split(","):
            device = torch.device(name.strip())
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            self.devices.append(device)
        self.device = self.devices[0]
        if len(self.devices) > 1 and self.max_tokens > D1Engine.max_tokens:  # d1-3B, or a checkpoint on its code
            raise ValueError(f"{self.model_name} runs on one device, and OPENJEV_DEVICE names "
                             f"{len(self.devices)} ({self.s.device}); name one, such as cuda:1")
        self.caps = {}
        if self.s.d1_gpu_memory:
            for device in self.gpus:
                self._cap(device, self.s.d1_gpu_memory * GiB / len(self.gpus))
        # Built on the CPU, then moved: d1-2B fuses its projections as its runner starts, and there no GPU holds
        # the weights twice over (the allocator would keep that memory)
        self.model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True, dtype=torch.bfloat16)
        engine = self.model.engine
        if len(self.devices) == 1:
            self.model.to(self.device)
        else:
            from accelerate import dispatch_model

            dispatch_model(self.model, self._device_map())
        engine.device = self.device  # where the runner puts a request's inputs: the embeddings'
        engine.token_budget = self.s.d1_batch_tokens  # the most tokens in one forward of a call
        if len(self.gpus) > 1:
            self._plan_every_device()
        if self.s.d1_compile != "off":
            for name in ("recompile_limit", "cache_size_limit"):  # every warm-up shape keeps its graph
                if hasattr(torch._dynamo.config, name):
                    setattr(torch._dynamo.config, name, 256)
            self._compile()
        self._guard()
        if self.s.warmup:
            self._warm()
        if self.gpus:
            peaks = {device: torch.cuda.max_memory_reserved(device) for device in self.gpus}
            if not self.s.d1_gpu_memory:
                for device, peak in peaks.items():
                    self._cap(device, peak + GiB // 4)
            memory = ", ".join(f"{device}: {peaks[device] / GiB:.2f} GiB at the warm-up's peak, capped at "
                               f"{self.caps[device] / GiB:.2f}" for device in self.gpus)
            print(f"openjev: {self.model_name} ready in {time.time() - started:.0f} s; GPU memory {memory}",
                  flush=True)
        if self.s.d1_compile != "off":
            # A shape the warm-up missed: read eagerly (warm), or compiled first, which logs it (always)
            if self.s.d1_compile == "warm":
                torch.compiler.set_stance("eager_on_recompile")
            else:
                torch._logging.set_logs(recompiles=True)

    @property
    def gpus(self):
        return list(dict.fromkeys(device for device in self.devices if device.type == "cuda"))

    def _cap(self, device, nbytes):
        total = self.torch.cuda.get_device_properties(device).total_memory
        self.caps[device] = min(nbytes, total)
        self.torch.cuda.set_per_process_memory_fraction(self.caps[device] / total, device)

    def _device_map(self):
        """The checkpoint over OPENJEV_DEVICE's devices, its language model's layers split so each holds about
        as many bytes: the first also holds the vision tower, the embeddings and the (tied) head. d1-2B's
        runner reads a model so spread (its attention plans each device's part); d1-3B's moves the model onto
        one device and packs its questions in a tree its layers would not see moved, so it is refused."""

        def size(module):
            return sum(p.numel() * p.element_size() for p in module.parameters())

        model = self.model
        index = [d.index if d.type == "cuda" else d.type for d in self.devices]
        lm = model.model.language_model
        layers = list(lm.layers)
        share = size(model) / len(index)
        device_map = {f"model.{name}": index[0] for name, _ in model.model.named_children()
                      if name != "language_model"}
        device_map |= {name: index[0] for name, _ in model.named_children() if name != "model"}
        device_map |= {f"model.language_model.{name}": index[0] for name, _ in lm.named_children()
                       if name != "layers"}
        held, at = size(model) - sum(size(layer) for layer in layers), 0
        for i, layer in enumerate(layers):
            if at < len(index) - 1 and held + size(layer) / 2 > share * (at + 1):
                at += 1
            device_map[f"model.language_model.layers.{i}"] = index[at]
            held += size(layer)
        return device_map

    def _compile(self):
        """torch.compile each layer, not the whole model (regional compilation): the layers of a kind share one
        graph, so a new shape traces one layer of each kind, not the model, and the warm-up takes seconds,
        not minutes. The language model's decoder layers whole; in the vision tower only what a picture's
        count and size do not shape (its MLPs and norms: its convolutions loop over the pictures, which
        would make a graph for every count), and the projector. Speed as the whole model compiled, within
        a few percent (d1-2B on an RTX PRO 6000: 13.7 ms a 1k-token state either way)."""
        body = self.model.model
        for layer in body.language_model.layers:
            layer.compile(dynamic=True)
        tower = body.vision_tower
        for layer in getattr(tower, "layers", None) or tower.encoder.layers:
            for name in ("feed_forward", "mlp", "operator_norm", "ffn_norm", "layer_norm1", "layer_norm2"):
                if (part := getattr(layer, name, None)) is not None:
                    part.compile(dynamic=True)
        body.multi_modal_projector.compile(dynamic=True)

    def _plan_every_device(self):
        """d1-2B over several GPUs: its attention mask (`attention.Sees`) plans the first device's varlen calls as
        it is made, outside the compiled layers, and another device's in the first layer there, inside one,
        where the plan's sizes would be traced as constants (a compile for every length). Plan them all as the
        mask is made."""
        attention = sys.modules[type(self.model.engine).__module__.rsplit(".", 1)[0] + ".attention"]
        made, devices = attention.Sees.__post_init__, self.gpus

        def post_init(sees):
            made(sees)
            if sees.real.is_cuda:
                for device in devices:
                    if device not in sees._calls:
                        sees._calls[device] = sees._plan(device)

        attention.Sees.__post_init__ = post_init

    def _runner_forward(self):
        """d1-2B's runner reads every forward through `slots.slot_logits`; d1-3B's has none."""
        runner = sys.modules[type(self.model.engine).__module__]
        return runner if hasattr(runner, "slot_logits") else None

    def _guard(self):
        """Every forward refuses a sequence over max_tokens before it runs, and forwards take turns."""
        lock, check = self.forward_lock, self._check
        runner = self._runner_forward()
        if runner is not None:  # d1-2B: ids [rows, longest row]
            forward = runner.slot_logits

            def slot_logits(model, ids, *args, **kwargs):
                check(ids.shape[1])
                with lock:
                    return forward(model, ids, *args, **kwargs)

            runner.slot_logits = slot_logits
            return
        engine = self.model.engine  # d1-3B: one prompt, or a trunk and its branches packed
        one_pass, answer = engine._one_pass, self.model.answer

        def one(*args, **kwargs):
            check(kwargs["input_ids"].shape[1])
            with lock:
                return one_pass(*args, **kwargs)

        def tree(trunk, questions, lengths, **vision):
            check(trunk.shape[1] + int(lengths.max()))
            with lock:
                return answer(trunk, questions, lengths, **vision)

        engine._one_pass, self.model.answer = one, tree

    def _check(self, tokens):
        if tokens > self.max_tokens:
            raise TooLong(tokens)

    def _warm(self):
        """Compile every shape a request takes, and reach the memory peak, before /health is up: single
        requests of each length, question count and type mix, with no, one, a big and two pictures; the
        longest request; and batches of each size the workers make."""
        from PIL import Image, ImageDraw

        started = time.time()
        tok = self.model.engine.tokenizer
        line = "Order 4471 arrived late and the box was torn; the customer asks what happens next. "
        filler = tok.encode(line * (self.max_tokens // 8), add_special_tokens=False)

        def state(tokens):
            return tok.decode(filler[:tokens])

        def picture(w, h):
            im = Image.new("RGB", (w, h), (235, 235, 235))
            draw = ImageDraw.Draw(im)
            for i in range(0, h, 40):
                draw.text((10, i), f"row {i}: order {i * 7} pending", fill=(0, 0, 0))
            return im

        kinds = [{"type": "noul", "instructions": "Is the customer upset?"},
                 {"type": "choice", "instructions": "What do they want?",
                  "criteria": {"refund": "money back", "replace": "a new one", "info": None}},
                 {"type": "score", "instructions": "How urgent?", "criteria": ["low", "mid", "high", "very", "now"]},
                 {"type": "choice", "instructions": "Which order?", "criteria": {f"o{i}": None for i in range(40)}}]

        def questions(n):
            return {f"q{i}": kinds[i % len(kinds)] for i in range(n)}

        small, big = picture(320, 240), picture(1600, 1000)
        lengths = sorted({min(t, self.max_tokens // 2) for t in (20, 300, 3000)})  # under OPENJEV_D1_MAX_TOKENS
        singles = [(state(t), questions(n), pics) for t in lengths for n in (1, 2, 4, 5, 9)
                   for pics in ([], [small])]
        singles += [(state(300), questions(1), [big]), (state(300), questions(3), [big]),
                    (state(100), questions(1), [small, small]), (None, questions(2), [small])]
        calls = 0

        def run(requests):
            nonlocal calls
            calls += 1
            return self.model.system_one_batch(requests)

        for r in singles:
            run([r])
        longest = self.max_tokens - 400  # room for the prompt and a question
        while longest > 0:
            try:
                run([(state(longest), questions(1), [])])
                run([(state(longest), questions(5), [])])
                break
            except TooLong:
                longest -= 200
        # Batches: the attention plan differs by whether every row is one question (and whether rows pad), so
        # each mix is compiled: one question each, several, both, equal lengths; text alone and with pictures.
        one = [r for r in singles if len(r[1]) == 1]
        mixes = [[r for r in one if not r[2]], [r for r in singles if not r[2] and len(r[1]) > 1],
                 [r for r in singles if not r[2]], [r for r in one if r[2]], [r for r in singles if r[2]],
                 one, singles, [one[0]]]
        # Each batch as the workers make them (`_fill`), so the memory peak is one real traffic reaches.
        for size in (2, 3, 4, 8, 16, 32, 64, 256):
            for mix in mixes:
                run(self._fill(mix[i % len(mix)] for i in range(size)))
        for device in self.gpus:
            self.torch.cuda.synchronize(device)
        print(f"openjev: {self.model_name} warm-up ({calls} calls, longest request {longest} tokens) in "
              f"{time.time() - started:.0f} s", flush=True)

    # --------------------------------------------------------------- serving

    def _cost(self, request):
        state, questions, images = request
        return len(str(state)) // 3 + 40 * len(questions) + 1500 * len(images)

    def _fits(self, used, request):
        """Whether `request` joins a batch whose requests cost `used` (none yet: always)."""
        return not used or used + self._cost(request) <= self.s.d1_batch_tokens

    def _fill(self, requests):
        """The longest run of `requests` one call reads, as `_worker` batches them."""
        batch, used = [], 0
        for r in requests:
            if not self._fits(used, r):
                break
            batch.append(r)
            used += self._cost(r)
        return batch

    def _worker(self):
        while True:
            with self.cv:
                while not self.pending:
                    self.cv.wait()
                batch, used = [], 0
                while self.pending and self._fits(used, self.pending[0][0]):
                    used += self._cost(self.pending[0][0])
                    batch.append(self.pending.popleft())
            self._run(batch)

    def _run(self, batch):
        reqs, ready = [], []
        for (state, questions, images), fut, loop in batch:
            try:
                reqs.append((state, questions, [decode_image(part) for part in images]))
                ready.append((fut, loop))
            except Exception as e:  # noqa: BLE001 - api.image_parts checked it; a corrupt file is still the caller's
                self._settle(fut, loop, error=SchemaError(f"{self.model_name} could not read an image: {e}"))
        if not reqs:
            return
        try:
            outs = [(out, None) for out in self.model.system_one_batch(reqs)]
        except Exception:  # noqa: BLE001 - one request's fault, or the batch's: read each alone
            outs = [self._alone(r) for r in reqs] if len(reqs) > 1 else [self._alone(reqs[0])]
        for (fut, loop), (out, error) in zip(ready, outs):
            self._settle(fut, loop, out, error)

    def _alone(self, request):
        try:
            return self.model.system_one_batch([request])[0], None
        except TooLong as e:
            return None, SchemaError(f"The request is {e.tokens} tokens, more than the {self.max_tokens} "
                                     f"{self.model_name} reads at once. Shorten the state or send fewer images.")
        except self.torch.OutOfMemoryError:
            return None, Overloaded(f"{self.model_name} is at capacity. Retry shortly.")
        except ValueError as e:  # the checkpoint's own checks on a request
            return None, SchemaError(f"{self.model_name}: {e}")
        except Exception as e:  # noqa: BLE001
            log.exception("%s: a read failed", self.model_name)
            return None, e

    @staticmethod
    def _settle(fut, loop, out=None, error=None):
        def done():
            if not fut.done():  # the caller may have gone
                fut.set_exception(error) if error is not None else fut.set_result(out)

        loop.call_soon_threadsafe(done)

    async def read_async(self, state, qs, images=None):
        """[probabilities per question, in the caller's option order], input tokens. The questions go to the
        checkpoint as the caller wrote them."""
        questions = {q["key"]: {"type": q["type"], "instructions": q["raw_instructions"] or "",
                                "criteria": q["criteria"]} for q in qs}
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        with self.cv:
            self.pending.append(((state, questions, list(images or [])), fut, loop))
            self.cv.notify()
        out = await fut
        probs = []
        for q in qs:
            a = out["answers"][q["key"]]
            if q["type"] == "noul":
                probs.append([a["noul"], 1 - a["noul"]])
            else:  # a choice by option name, a score by level index, as Jev's answers are keyed
                probs.append([a["probabilities"][name] for name, _ in q["choices"]])
        return probs, out["usage"]["input_tokens"]


class D13BEngine(D1Engine):
    """d1-3B (3.1B, LFM2.5-VL-3B): text and images, up to 32,768 tokens."""

    model_name = "d1-3b"
    repo = "LiquidAI/d1-3B"
    revision = "05b80faf55536582ad5ffb2da7456f6a653acf71"
    max_tokens = 32768
