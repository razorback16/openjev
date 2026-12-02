"""SmoothQuant (Xiao et al.) folded into pplx-decider-v1.3, then the same data-free W8A8 as quant.py
(SCHEME=W4A8: int4 weights, int8 activations).
  input_layernorm -> q,k,v (full-attention layers); post_attention_layernorm -> gate,up; up -> down.
Exact in real arithmetic: RMSNorm scales by (1 + w), so w' = (1 + w) / s - 1; up's rows / s, down's columns * s.
usage: smooth_quant.py CKPT STATS.pt OUT ALPHA"""
import json, os, shutil, sys
from pathlib import Path
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

ckpt, stats, out, alpha = Path(sys.argv[1]), torch.load(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])
GDN = os.environ.get("GDN") == "1"  # also W8A8 the Gated DeltaNet projections (all but b and a)
GDN_WEIGHTS = {"w8a16": "W8A16", "w4a16": "W4A16"}.get(os.environ.get("GDN"))  # or weights only for them (no smoothing needed)
SCHEME = os.environ.get("SCHEME", "W8A8")
model = Qwen3_5Model.from_pretrained(str(ckpt), dtype=torch.bfloat16, device_map="cpu").eval()

def scales(act, weights):
    w = torch.cat([m.weight.float() for m in weights]).abs().amax(0).clamp(min=1e-5)
    return (act.clamp(min=1e-5).pow(alpha) / w.pow(1 - alpha)).clamp(min=1e-5)

@torch.no_grad()
def fold_norm(norm, linears, s):
    norm.weight.copy_(((1 + norm.weight.float()) / s - 1).to(norm.weight.dtype))
    for m in linears:
        m.weight.mul_(s.to(m.weight.dtype)[None, :])

worst = []
for i, layer in enumerate(model.language_model.layers):
    p = f"layers.{i}."
    if hasattr(layer, "self_attn"):
        a = layer.self_attn
        s = scales(stats[p + "self_attn.q_proj"], [a.q_proj, a.k_proj, a.v_proj])
        fold_norm(layer.input_layernorm, [a.q_proj, a.k_proj, a.v_proj], s)
    elif GDN:
        g = layer.linear_attn
        ins = [g.in_proj_qkv, g.in_proj_z, g.in_proj_b, g.in_proj_a]  # b and a stay bf16, but read the same input
        s = scales(stats[p + "linear_attn.in_proj_qkv"], ins[:2])
        fold_norm(layer.input_layernorm, ins, s)
        # out_proj reads norm(x) * w * silu(z): w (head_v_dim) is shared by the heads, so one scale
        # per head channel, from the largest activation and weight column over the heads
        hv = g.norm.weight.numel()
        act = stats[p + "linear_attn.out_proj"].view(-1, hv).amax(0)
        w = g.out_proj.weight.float().abs().view(g.out_proj.weight.shape[0], -1, hv).amax((0, 1)).clamp(min=1e-5)
        s = (act.clamp(min=1e-5).pow(alpha) / w.pow(1 - alpha)).clamp(min=1e-5)
        with torch.no_grad():
            g.norm.weight.div_(s.to(g.norm.weight.dtype))
            g.out_proj.weight.mul_(s.repeat(g.out_proj.weight.shape[1] // hv).to(g.out_proj.weight.dtype)[None, :])
    m = layer.mlp
    s = scales(stats[p + "mlp.gate_proj"], [m.gate_proj, m.up_proj])
    fold_norm(layer.post_attention_layernorm, [m.gate_proj, m.up_proj], s)
    s = scales(stats[p + "mlp.down_proj"], [m.down_proj])
    with torch.no_grad():
        m.up_proj.weight.div_(s.to(m.up_proj.weight.dtype)[:, None])
        m.down_proj.weight.mul_(s.to(m.down_proj.weight.dtype)[None, :])
    worst.append(float(stats[p + "mlp.down_proj"].max() / stats[p + "mlp.down_proj"].median()))
print("down_proj input outlier ratio (max/median) per layer, top 5:", sorted(worst)[-5:])
ignore = ["re:.*visual.*", "re:.*embed_tokens.*"] + (
    ["re:.*linear_attn.in_proj_b$", "re:.*linear_attn.in_proj_a$"] if GDN else ["re:.*linear_attn.*"])
recipe = [QuantizationModifier(targets="Linear", scheme=SCHEME, ignore=ignore)]
if GDN_WEIGHTS:
    recipe.append(QuantizationModifier(targets=["re:.*linear_attn.in_proj_qkv$", "re:.*linear_attn.in_proj_z$",
                                                 "re:.*linear_attn.out_proj$"], scheme=GDN_WEIGHTS))
oneshot(model=model, recipe=recipe)
# int4 weights with int8 activations default to int-quantized (a byte per weight), which vLLM runs on
# its slow W4A8 path; packed, it uses the Humming int4 x int8 kernel.
model.save_pretrained(str(out), save_compressed=True,
                      **({"quantization_format": "pack-quantized"} if SCHEME.startswith("W4") else {}))
for f in ckpt.iterdir():
    if f.name.startswith("model") or f.name in ("config.json", "release-manifest.json", "locate-span"):
        continue
    shutil.copytree(f, out / f.name, dirs_exist_ok=True) if f.is_dir() else shutil.copy(f, out / f.name)
cfg = json.loads((out / "config.json").read_text())
cfg["quantization_config"]["ignore"].append("score")
(out / "config.json").write_text(json.dumps(cfg, indent=2))
print("saved", out)
