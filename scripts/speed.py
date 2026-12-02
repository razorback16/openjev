"""The speed benchmark behind docs/speed.md: the same requests and the same grid for every model.

usage: python scripts/speed.py --jevbench DIR --url URL --model MODEL --out OUT.jsonl
                               --states 100,1000,4000,16000 [--image]

DIR is a checkout of https://github.com/fstandhartinger/jevbench (its datasets/public/*.jsonl).
Each request asks 3 JevBench public questions about a state cut from JevBench's states to the
given length (about 4 characters a token). --image adds a cell with a 1k-token state and a
1,600 x 1,000 PNG (needs Pillow). Every cell runs once at 1 request at a time and once at 16, for
CELL_S seconds (default 20; 30 for states of 4k tokens or more). Rows are appended to OUT as JSON
lines and printed: requests per second, p50 and p95 latency, mean input tokens and errors.
"""
import argparse
import base64
import concurrent.futures as cf
import io
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--jevbench", required=True, type=Path, help="a checkout of the JevBench repository")
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--states", default="100,1000,4000,16000", help="state lengths in tokens, comma-separated")
ap.add_argument("--image", action="store_true", help="add the 1k-token state + image cell")
args = ap.parse_args()

states = [int(x) for x in args.states.split(",")]
CELL_S = float(os.environ.get("CELL_S", "20"))
rng = random.Random(3)
jev = [json.loads(line) for f in ("easy", "hard", "original")
       for line in open(args.jevbench / "datasets" / "public" / f"{f}.jsonl")]
text = "\n\n".join(r["state"] if isinstance(r["state"], str) else json.dumps(r["state"]) for r in jev)
while len(text) < 80000 * 4:
    text += "\n\n" + text
Q = [r["question"] for r in jev]


def image():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (1600, 1000), (240, 240, 240))
    d = ImageDraw.Draw(im)
    for i in range(30):
        d.text((40, 30 * i + 20), f"Row {i}: order #{rng.randint(1000, 9999)} status pending", fill=(0, 0, 0))
    b = io.BytesIO()
    im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


IMG = image() if args.image else None


def request(tokens, img):
    start = rng.randrange(len(text) - tokens * 4 - 1)
    body = {"model": args.model, "state": text[start:start + tokens * 4],
            "questions": {f"q{i}": q for i, q in enumerate(rng.sample(Q, 3))}}
    if img:
        body["images"] = [IMG]
    return body


def post(body):
    r = urllib.request.Request(args.url + "/v1/systemone", json.dumps(body).encode(),
                               {"content-type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=900) as f:
            res = json.loads(f.read())
        return time.time() - t, res["usage"]["input_tokens"], None
    except urllib.error.HTTPError as e:
        return time.time() - t, 0, f"{e.code} {e.read()[:120]!r}"


def cell(tokens, img, conc):
    secs = CELL_S if tokens < 4000 else max(CELL_S, 30)
    lat, toks, errs = [], [], []
    t0 = time.time()
    with cf.ThreadPoolExecutor(conc) as ex:
        futs = set()
        while time.time() - t0 < secs or futs:
            while time.time() - t0 < secs and len(futs) < conc:
                futs.add(ex.submit(post, request(tokens, img)))
            done, futs = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
            for f in done:
                dt, tk, err = f.result()
                if err:
                    errs.append(err)
                else:
                    lat.append(dt)
                    toks.append(tk)
    wall = time.time() - t0
    lat.sort()
    row = {"model": args.model, "state": tokens, "image": img, "conc": conc, "n": len(lat), "errors": len(errs),
           "req_s": round(len(lat) / wall, 2), "input_tokens": round(sum(toks) / max(len(toks), 1)),
           "p50": round(lat[len(lat) // 2], 4) if lat else None,
           "p95": round(lat[max(int(len(lat) * .95) - 1, 0)], 4) if lat else None}
    if errs:
        row["first_error"] = errs[0]
    return row


for _ in range(3):  # warm up
    post(request(states[0], False))
with open(args.out, "a") as f:
    for tokens, img in [(t, False) for t in states] + ([(1000, True)] if args.image else []):
        for conc in (1, 16):
            row = cell(tokens, img, conc)
            print(json.dumps(row), flush=True)
            f.write(json.dumps(row) + "\n")
