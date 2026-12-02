"""Data-free quantizations of pplx-decider-v1.3 for the 3090s (compressed-tensors, for vLLM).
MLPs of all 64 layers and the 16 full-attention layers' projections; the Gated DeltaNet blocks,
the vision tower, the embeddings and the readout stay bf16 (amd/Qwen3.8-27B-w8a8's selection).
GDN=1 quantizes the Gated DeltaNet projections too (all but b and a), with the same scheme.
usage: quant.py CHECKPOINT OUT SCHEME   (SCHEME: W8A8, W4A16, FP8_DYNAMIC, NVFP4A16, ...)"""
import json, shutil, sys
from pathlib import Path
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

ckpt, out, scheme = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
model = Qwen3_5Model.from_pretrained(str(ckpt), dtype=torch.bfloat16, device_map=__import__("os").environ.get("DEVICE", "cuda"))
gdn = ["re:.*linear_attn.in_proj_b$", "re:.*linear_attn.in_proj_a$"] if __import__("os").environ.get("GDN") == "1" else ["re:.*linear_attn.*"]
ignore = ["re:.*visual.*", "re:.*embed_tokens.*"] + gdn + __import__("os").environ.get("EXTRA_IGNORE", "").split(",") * bool(__import__("os").environ.get("EXTRA_IGNORE"))
oneshot(model=model, recipe=QuantizationModifier(targets="Linear", scheme=scheme, ignore=ignore))
model.save_pretrained(str(out), save_compressed=True)
# everything else of the release: tokenizer, processor, protocol, readout, source, license
for p in ckpt.iterdir():
    if p.name.startswith("model") or p.name in ("config.json", "release-manifest.json", "locate-span"):
        continue
    dest = out / p.name
    shutil.copytree(p, dest, dirs_exist_ok=True) if p.is_dir() else shutil.copy(p, dest)
cfg = json.loads((out / "config.json").read_text())
# vLLM's readout layer is "score" (D3ForSequenceClassification); it stays bf16
cfg["quantization_config"]["ignore"].append("score")
(out / "config.json").write_text(json.dumps(cfg, indent=2))
print(cfg["architectures"], cfg.get("quantization_config", {}).get("format"))
print(sum(f.stat().st_size for f in out.glob("model*.safetensors")) / 2**30, "GiB")
