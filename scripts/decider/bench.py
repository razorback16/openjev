"""Decider throughput over a grid of state sizes, question counts and concurrency (JevBench text as states).
usage: bench.py URL MODEL [seconds per cell]"""
import base64, io, json, os, random, statistics, sys, time, concurrent.futures as cf, urllib.request
from pathlib import Path
url, model = sys.argv[1], sys.argv[2]
JEV = Path(os.environ.get("JEVBENCH", Path.home() / "jevbench")) / "datasets/public"
secs = float(sys.argv[3]) if len(sys.argv) > 3 else 20
rng = random.Random(3)
jev = [json.loads(l) for f in ("easy", "hard", "original") for l in open(JEV / f"{f}.jsonl")]
text = "\n\n".join(r["state"] if isinstance(r["state"], str) else json.dumps(r["state"]) for r in jev)
Q = [r["question"] for r in jev]

def image():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (1600, 1000), (240, 240, 240)); d = ImageDraw.Draw(im)
    for i in range(30): d.text((40, 30 * i + 20), f"Row {i}: order #{rng.randint(1000, 9999)} status pending", fill=(0, 0, 0))
    b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

IMG = image()

def request(tokens, nq, img):
    start = rng.randrange(len(text) - tokens * 4 - 1)
    body = {"model": model, "state": text[start:start + tokens * 4], "questions": {f"q{i}": q for i, q in enumerate(rng.sample(Q, nq))}}
    if img: body["images"] = [IMG]
    return body

def post(body):
    r = urllib.request.Request(url + "/v1/systemone", json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(r, timeout=600) as f:
        out = json.loads(f.read())
    return time.time() - t, out["usage"]["input_tokens"]

def cell(tokens, nq, img, conc):
    lat, toks, n = [], 0, 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(conc) as ex:
        futs = set()
        while time.time() - t0 < secs or futs:
            while time.time() - t0 < secs and len(futs) < conc:
                futs.add(ex.submit(post, request(tokens, nq, img)))
            done, futs = cf.wait(futs, return_when=cf.FIRST_COMPLETED)
            for f in done:
                dt, tk = f.result(); lat.append(dt); toks += tk; n += 1
    wall = time.time() - t0
    lat.sort()
    return {"state": tokens, "questions": nq, "image": img, "conc": conc, "req_s": round(n / wall, 2),
            "tok_s": round(toks / wall), "p50": round(lat[len(lat) // 2], 3), "p95": round(lat[int(len(lat) * .95) - 1], 3), "n": n}

post(request(100, 1, False))
grid = [(1000, 3, False), (1000, 8, False), (4000, 3, False), (8000, 3, False), (8000, 8, False), (16000, 3, False), (1000, 3, True)]
for tokens, nq, img in grid:
    for conc in (1, 16):
        print(json.dumps(cell(tokens, nq, img, conc)), flush=True)
