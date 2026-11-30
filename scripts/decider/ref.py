"""bf16 reference with Perplexity's own pplx_decider (reference path, separate mode).
usage: ref.py CHECKPOINT REQUESTS.jsonl OUT.jsonl"""
import json, sys, time
from pathlib import Path
ckpt, src, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, str(ckpt / "source" / "src"))
import torch
from pplx_decider import Decider
d = Decider.from_pretrained(ckpt, device="cuda", fast=False, mode="separate", locate=False)
rows = [json.loads(l) for l in open(src)]
done = set()
if Path(out).exists():
    done = {json.loads(l)["id"] for l in open(out)}
t0 = time.time()
with open(out, "a") as f:
    for i in range(0, len(rows), 8):
        group = [r for r in rows[i:i + 8] if r["id"] not in done]
        if not group:
            continue
        try:
            logits = d.logits([r["request"] for r in group])
        except Exception as e:  # one at a time, to isolate the failing request
            logits = []
            for r in group:
                try:
                    logits += d.logits([r["request"]])
                except Exception as e1:
                    logits.append({"\u0000error": f"{type(e1).__name__}: {e1}"})
        for r, lg in zip(group, logits):
            rec = {"id": r["id"], "source": r["source"]}
            if "\u0000error" in lg:
                rec["error"] = lg["\u0000error"]
            else:
                plans = d.encoder.plan(r["request"], d.max_length, "separate")
                rec["logits"] = lg
                rec["probs"] = {k: (torch.tensor(v) / d.temperature).softmax(-1).tolist() for k, v in lg.items()}
                rec["tokens"] = sum(p.length for p in plans)
            f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"{i + len(group)}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
