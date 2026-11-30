"""Compares an OpenJev server's answers with a reference (ref.py output).
usage: cmp.py URL MODEL REQUESTS.jsonl REF.jsonl [OUT.jsonl] [CONCURRENCY]"""
import json, sys, time, statistics, collections, concurrent.futures as cf, urllib.request
url, model, src, ref = sys.argv[1:5]
out = sys.argv[5] if len(sys.argv) > 5 else None
conc = int(sys.argv[6]) if len(sys.argv) > 6 else 8
reqs = {json.loads(l)["id"]: json.loads(l) for l in open(src)}
refs = {r["id"]: r for r in map(json.loads, open(ref)) if "probs" in r}

def order(q, a):
    if q["type"] == "noul":
        return [1 - a["noul"], a["noul"]]
    if q["type"] == "choice":
        return [a["probabilities"][k] for k in q["criteria"]]
    return [a["probabilities"][str(i)] for i in range(len(q["criteria"]))]

def call(rid):
    body = dict(reqs[rid]["request"], model=model)
    r = urllib.request.Request(url + "/v1/systemone", json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=600) as f:
            return rid, json.loads(f.read()), time.time() - t
    except urllib.error.HTTPError as e:
        return rid, {"error": e.code, "body": e.read().decode()[:300]}, time.time() - t

t0 = time.time()
with cf.ThreadPoolExecutor(conc) as ex:
    results = list(ex.map(call, list(refs)))
wall = time.time() - t0
stats = collections.defaultdict(lambda: {"n": 0, "agree": 0, "dp": [], "maxdp": 0.0})
errors, lat, rows = [], [], []
for rid, res, dt in results:
    lat.append(dt)
    if "answers" not in res:
        errors.append((rid, res)); continue
    req = reqs[rid]["request"]
    for k, q in req["questions"].items():
        if (q["type"] == "choice" and len(q["criteria"]) == 1) or (q["type"] == "score" and len(q["criteria"]) == 1):
            continue
        p, rp = order(q, res["answers"][k]), refs[rid]["probs"][k]
        s = stats[reqs[rid]["source"].split("/")[-1]]
        s["n"] += 1
        s["agree"] += max(range(len(p)), key=p.__getitem__) == max(range(len(rp)), key=rp.__getitem__)
        d = [abs(a - b) for a, b in zip(p, rp)]
        s["dp"].append(sum(d) / len(d)); s["maxdp"] = max(s["maxdp"], max(d))
        rows.append({"id": rid, "q": k, "p": p, "ref": rp})
tot = {"n": 0, "agree": 0, "dp": []}
print(f"{'source':28} {'n':>5} {'top agree':>10} {'mean|dp|':>9} {'max|dp|':>8}")
for name, s in sorted(stats.items()):
    tot["n"] += s["n"]; tot["agree"] += s["agree"]; tot["dp"] += s["dp"]
    print(f"{name:28} {s['n']:5} {s['agree'] / s['n']:10.4f} {statistics.mean(s['dp']):9.5f} {s['maxdp']:8.4f}")
print(f"{'ALL':28} {tot['n']:5} {tot['agree'] / tot['n']:10.4f} {statistics.mean(tot['dp']):9.5f}")
print(f"errors {len(errors)} {errors[:3]}")
print(f"wall {wall:.1f}s for {len(results)} requests at concurrency {conc}; median latency {statistics.median(lat):.2f}s")
if out:
    with open(out, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
