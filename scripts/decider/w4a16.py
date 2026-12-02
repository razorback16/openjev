"""int4 weights (W4A16, group 128) of pplx-decider-v1.3 for one 24 GB GPU, calibrated on Decider's
own prompts (separate mode: state + one question) with its noncausal full attention.
METHOD=gptq (default; static activation order) or METHOD=autoround (SignSGD on rounding and
clipping, per decoder layer).
Quantizes every linear of the 64 language layers: the MLPs, the 16 full-attention layers'
projections and the Gated DeltaNet projections (all but b and a, which are tiny). The vision tower,
the embeddings and the readout stay bf16. vLLM runs it with Marlin's int4 kernel.
usage: w4a16.py CKPT CALIB.jsonl OUT N_SEQUENCES [MAX_TOKENS_PER_SEQUENCE]"""
import json, os, shutil, sys, time
from pathlib import Path
import torch
from datasets import Dataset

ckpt, calib, out, n = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
max_len = int(sys.argv[5]) if len(sys.argv) > 5 else 4096
METHOD = os.environ.get("METHOD", "gptq")
sys.path.insert(0, str(ckpt / "source/src"))
from transformers import AutoProcessor
from transformers.models.qwen3_5 import modeling_qwen3_5
from pplx_decider.protocol import Encoder, MIN_PIXELS
from llmcompressor import oneshot
from llmcompressor.pipelines.cache import IntermediatesCache


# The traced Qwen3_5Model's first subgraph lists its **kwargs ("_kwargs") as consumed, but the
# calibration batches never hold it, so llm-compressor 0.15's cache fails deleting it
def _delete(self, batch_index, consumed_names=None):
    intermediates = self.batch_intermediates[batch_index]
    for name in list(intermediates) if consumed_names is None else consumed_names:
        intermediates.pop(name, None)


IntermediatesCache.delete = _delete

cfg = json.loads((ckpt / "decision_config.json").read_text())
proc = AutoProcessor.from_pretrained(str(ckpt))
proc.image_processor.size = {"shortest_edge": MIN_PIXELS, "longest_edge": cfg["max_pixels"]}
enc = Encoder(proc, cfg["codes"])

# Calibration sequences exactly as separate mode builds them, text only, one per batch (no padding)
seqs = []
for line in open(calib):
    req = json.loads(line)["request"]
    if req.get("images"):
        continue
    seqs += [c.input_ids.tolist() for c in enc.plan(req, 32768, "separate") if c.length <= max_len]
    if len(seqs) >= n:
        break
seqs = seqs[:n]
print(f"{METHOD}: {len(seqs)} sequences, {sum(map(len, seqs))} tokens, longest {max(map(len, seqs))}", flush=True)
ds = Dataset.from_dict({"input_ids": seqs, "attention_mask": [[1] * len(s) for s in seqs]})

# Noncausal full attention without pplx_decider's mask hook (llm-compressor's tracer can't follow a
# kwargs pre-hook): with no padding, its mask is all-true, which is the same as no mask with
# is_causal off. The Gated DeltaNet layers stay causal.
modeling_qwen3_5.create_causal_mask = lambda **kw: None
model = modeling_qwen3_5.Qwen3_5Model.from_pretrained(str(ckpt), dtype=torch.bfloat16, device_map="cpu",
                                                      attn_implementation="sdpa").eval()
for layer in model.language_model.layers:
    if hasattr(layer, "self_attn"):
        layer.self_attn.is_causal = False

ignore = ["re:.*visual.*", "re:.*embed_tokens.*", "re:.*linear_attn.in_proj_b$", "re:.*linear_attn.in_proj_a$"]
if METHOD == "autoround":
    from llmcompressor.modifiers.autoround import AutoRoundModifier
    recipe = AutoRoundModifier(targets="Linear", scheme="W4A16", ignore=ignore, batch_size=1,
                               iters=int(os.environ.get("ITERS", "200")), enable_torch_compile=False,
                               device_ids=os.environ.get("DEVICE_IDS"))
else:
    from llmcompressor.modifiers.quantization import GPTQModifier
    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=ignore, actorder="static",
                          dampening_frac=float(os.environ.get("DAMP", "0.01")))
t0 = time.time()
oneshot(model=model, dataset=ds, recipe=recipe, num_calibration_samples=len(seqs), max_seq_length=max_len,
        sequential_targets=["Qwen3_5DecoderLayer"])
print(f"{METHOD} {time.time() - t0:.0f}s", flush=True)
model.save_pretrained(str(out), save_compressed=True)
for f in ckpt.iterdir():
    if f.name.startswith("model") or f.name in ("config.json", "release-manifest.json", "locate-span"):
        continue
    shutil.copytree(f, out / f.name, dirs_exist_ok=True) if f.is_dir() else shutil.copy(f, out / f.name)
c = json.loads((out / "config.json").read_text())
c["quantization_config"]["ignore"].append("score")  # vLLM's readout layer stays bf16
(out / "config.json").write_text(json.dumps(c, indent=2))
print("saved", out, sum(f.stat().st_size for f in out.glob("model*.safetensors")) / 2**30, "GiB")
