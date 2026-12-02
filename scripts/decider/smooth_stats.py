"""Per-input-channel absmax of the activations into the linears SmoothQuant smooths, with
Decider's own prompts and noncausal attention (pplx_decider). usage: smooth_stats.py CKPT CALIB.jsonl OUT.pt N"""
import json, sys, time, os
from pathlib import Path
import torch
ckpt, calib, out, n = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.path.insert(0, str(ckpt / "source/src"))
from transformers import AutoProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
from pplx_decider.model import enable_noncausal_full_attention
from pplx_decider.protocol import Encoder, MIN_PIXELS, left_pad
cfg = json.loads((ckpt / "decision_config.json").read_text())
proc = AutoProcessor.from_pretrained(str(ckpt)); proc.image_processor.size = {"shortest_edge": MIN_PIXELS, "longest_edge": cfg["max_pixels"]}
enc = Encoder(proc, cfg["codes"])
dev = os.environ.get("DEVICE", "cpu")
g = os.environ.get("GPU_GIB", "20") + "GiB"  # per GPU, with DEVICE=auto; the rest stays on the CPU
kw = {"device_map": "auto", "max_memory": {**{i: g for i in range(torch.cuda.device_count())}, "cpu": "200GiB"}} if dev == "auto" else {"device_map": dev}
model = Qwen3_5Model.from_pretrained(str(ckpt), dtype=torch.bfloat16, attn_implementation="sdpa", **kw).eval()
enable_noncausal_full_attention(model.language_model)
stats = {}
def hook(name):
    def f(mod, args):
        x = args[0].detach().reshape(-1, args[0].shape[-1]).abs().amax(0).float().cpu()
        stats[name] = torch.maximum(stats[name], x) if name in stats else x
    return f
for name, mod in model.language_model.named_modules():
    if name.endswith(("self_attn.q_proj", "mlp.gate_proj", "mlp.down_proj", "self_attn.o_proj", "linear_attn.in_proj_qkv", "linear_attn.out_proj")):
        mod.register_forward_pre_hook(hook(name))
rows = [json.loads(l)["request"] for l in open(calib)][:n]
t0 = time.time(); toks = 0
with torch.inference_mode():
    for i, req in enumerate(rows):
        for chunk in enc.plan(req, 32768, "separate"):
            inputs = {k: v.to(model.device if dev != "cpu" else "cpu") for k, v in left_pad([chunk], enc.pad_id).items()}
            model(**inputs, use_cache=False); toks += chunk.length
        if i % 8 == 0: print(f"{i + 1}/{len(rows)} {toks} tokens {time.time() - t0:.0f}s", flush=True)
torch.save(stats, out); print("saved", len(stats), f"{time.time() - t0:.0f}s")
