"""Builds Decider request sets in pplx_decider's schema (= Jev's):

  eval.jsonl   JevBench public (231), public-dataset validation samples, multi-question requests,
               long states (8k-24k tokens) and generated images: the bf16 reference is run on these.
  calib.jsonl  public-dataset *train* samples and JevBench-free long states, for quantization.

Each line: {"id", "source", "request"}. Images are data: URLs.
"""
import base64
import io
import json
import os
import random
import sys
from pathlib import Path

from datasets import load_dataset
from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1])
rng = random.Random(1234)
JEV = Path(os.environ.get("JEVBENCH", Path.home() / "jevbench")) / "datasets/public"  # JevBench checkout


def ds(name, split, config=None):
    return load_dataset(name, config, split=split)


def text_of(row, *keys):
    return "\n\n".join(str(row[k]) for k in keys)


# (dataset, config, state builder, question builder) per source
def ag_news(row):
    labels = ["World", "Sports", "Business", "Sci/Tech"]
    return row["text"], {"topic": {"type": "choice", "instructions": "Which section of a news site does this article belong in?",
                                   "criteria": {"world": "World news and politics", "sports": "Sports",
                                                "business": "Business and finance", "scitech": "Science and technology"}},
                         "positive": {"type": "noul", "instructions": "Is the news good news for the people involved?"}}, labels[row["label"]]


def emotion(row):
    names = ["sadness", "joy", "love", "anger", "fear", "surprise"]
    return row["text"], {"emotion": {"type": "choice", "instructions": "Which emotion does the writer express?",
                                     "criteria": {n: None for n in names}}}, names[row["label"]]


def sst2(row):
    return row["sentence"], {"positive": {"type": "noul", "instructions": "Is this movie review positive?"}}, row["label"]


def boolq(row):
    return f"Passage:\n{row['passage']}", {"answer": {"type": "noul", "instructions": row["question"].capitalize() + "?",
                                                      "criteria": {"true": "Yes, per the passage", "false": "No, per the passage"}}}, row["answer"]


def mnli(row):
    return f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}", {
        "relation": {"type": "choice", "instructions": "How does the premise relate to the hypothesis?",
                     "criteria": {"entailment": "The premise implies the hypothesis",
                                  "neutral": "Neither implies nor contradicts",
                                  "contradiction": "The premise contradicts the hypothesis"}}}, row["label"]


def yelp(row):
    return row["text"], {"stars": {"type": "score", "instructions": "How many stars did the reviewer give?",
                                   "criteria": ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]},
                         "recommend": {"type": "noul", "instructions": "Would the reviewer recommend the place?"}}, row["label"]


_INTENTS = {}


def massive(row):
    names = _INTENTS["names"]
    return row["text"], {"intent": {"type": "choice", "instructions": "What does the user want the assistant to do?",
                                    "criteria": {n: n.replace("_", " ") for n in names}}}, row["label_text"]


SOURCES = [
    ("fancyzhx/ag_news", None, "train", "test", ag_news),
    ("dair-ai/emotion", "split", "train", "validation", emotion),
    ("stanfordnlp/sst2", None, "train", "validation", sst2),
    ("google/boolq", None, "train", "validation", boolq),
    ("nyu-mll/multi_nli", None, "train", "validation_matched", mnli),
    ("Yelp/yelp_review_full", None, "train", "test", yelp),
    ("SetFit/amazon_massive_intent_en-US", None, "train", "validation", massive),
]


def sample(split_rows, n):
    idx = rng.sample(range(len(split_rows)), min(n, len(split_rows)))
    return [split_rows[i] for i in idx]


def data_url(image, fmt="PNG"):
    buf = io.BytesIO()
    image.save(buf, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def screenshot(lines, size, bg=(245, 245, 247), banner=None):
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    f = font(max(14, size[1] // 30))
    y = size[1] // 12
    if banner:
        d.rectangle([0, 0, size[0], size[1] // 10], fill=banner)
    for line in lines:
        d.text((size[0] // 20, y), line, fill=(20, 20, 20), font=f)
        y += int(f.size * 1.6)
    return im


def bars(values, size):
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    w = size[0] // (len(values) * 2 + 1)
    top = max(values)
    for i, v in enumerate(values):
        x = w * (2 * i + 1)
        h = int((size[1] * 0.8) * v / top)
        d.rectangle([x, size[1] - h - 10, x + w, size[1] - 10], fill=(40, 90, 200))
    return im


def image_requests():
    ui = {"next": {"type": "choice", "instructions": "What should the agent do next on this screen?",
                   "criteria": {"retry_payment": "Retry the payment with another card", "contact_support": "Contact support",
                                "log_in": "Log in again", "nothing": "Nothing, the task is done"}},
          "error": {"type": "noul", "instructions": "Does the screen show an error?"}}
    cases = [
        (screenshot(["Payment failed", "Your card was declined (code 51).", "[ Try another card ]"], (1280, 800), banner=(200, 40, 40)), ui),
        (screenshot(["Session expired", "Please sign in again to continue.", "[ Sign in ]"], (1920, 1080), banner=(60, 60, 60)), ui),
        (screenshot(["Order confirmed", "Order #A-20931 will arrive Thursday.", "Thank you!"], (3000, 2000), banner=(30, 150, 70)), ui),
        (screenshot(["Error 401: Unauthorized", "The API key was rejected."], (640, 480)), ui),
        (bars([3, 5, 9, 4], (1200, 900)), {"trend": {"type": "choice", "instructions": "Which bar is the tallest?",
                                                   "criteria": {"first": None, "second": None, "third": None, "fourth": None}}}),
        (bars([9, 7, 4, 2], (800, 600)), {"falling": {"type": "noul", "instructions": "Do the bars decrease from left to right?"}}),
        (Image.new("RGB", (512, 512), (220, 30, 30)), {"color": {"type": "choice", "instructions": "What color is the image?",
                                                                 "criteria": {"red": None, "green": None, "blue": None}}}),
        (Image.new("RGB", (300, 200), (30, 30, 220)), {"color": {"type": "choice", "instructions": "What color is the image?",
                                                                 "criteria": {"red": None, "green": None, "blue": None}}}),
    ]
    out = []
    for i, (im, qs) in enumerate(cases):
        out.append({"id": f"image-{i}", "source": "image",
                    "request": {"state": "A screenshot from the user's browser session." if i < 4 else "An image.",
                                "images": [data_url(im)], "questions": qs}})
    two = {"id": "image-two", "source": "image",
           "request": {"state": "Two screenshots, in order.", "images": [data_url(cases[0][0]), data_url(cases[2][0])],
                       "questions": {"final": {"type": "noul", "instructions": "Did the second attempt succeed?"}}}}
    return out + [two]


def long_requests(states, n, prefix):
    """Several documents in one state; the question is about one of them (8k-24k tokens)."""
    out = []
    for i in range(n):
        docs = rng.sample(states, rng.randint(3, 7))
        target = rng.randrange(len(docs))
        row = docs[target]
        body = "\n\n".join(f"Document {j + 1}:\n{d['state']}" for j, d in enumerate(docs))
        q = dict(row["question"])
        q["instructions"] = f"Answer about Document {target + 1} only. " + (q.get("instructions") or "")
        out.append({"id": f"{prefix}-{i}", "source": "long", "request": {"state": body, "questions": {"q": q}}})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jev = [json.loads(l) for f in ("easy", "hard", "original") for l in open(JEV / f"{f}.jsonl")]
    evals = [{"id": r["id"], "source": "jevbench", "expected": r["expected"],
              "request": {"state": r["state"], "questions": {"q": r["question"]}}} for r in jev]
    calib = []
    for name, config, train, val, build in SOURCES:
        tr, va = ds(name, train, config), ds(name, val, config)
        if build is massive:
            _INTENTS["names"] = sorted(set(tr["label_text"]))
        for split, rows, n, dest in (("val", va, 50, evals), ("train", tr, 60, calib)):
            for k, row in enumerate(sample(rows, n)):
                state, qs, label = build(row)
                if dest is calib or k % 3:  # most eval requests: one question; some: all of them
                    key = rng.choice(list(qs))
                    qs = {key: qs[key]}
                dest.append({"id": f"{name.split('/')[-1]}-{split}-{k}", "source": name, "label": str(label),
                             "request": {"state": state, "questions": qs}})
    # multi-question requests over JevBench states
    for i, r in enumerate(rng.sample(jev, 20)):
        others = rng.sample(jev, 3)
        qs = {"q": r["question"], **{f"o{j}": o["question"] for j, o in enumerate(others)}}
        evals.append({"id": f"multi-{i}", "source": "multi", "request": {"state": r["state"], "questions": qs}})
    evals += long_requests(jev, 16, "long")
    evals += image_requests()
    # calibration long states from the train splits' text (no JevBench)
    pool = [c["request"] for c in calib if len(c["request"]["state"]) > 400]
    for i in range(24):
        docs = rng.sample(pool, 30)
        q = docs[0]["questions"]
        state = "\n\n".join(f"Item {j + 1}:\n{d['state']}" for j, d in enumerate(docs))
        calib.append({"id": f"calib-long-{i}", "source": "long", "request": {"state": state, "questions": q}})
    rng.shuffle(calib)
    for name, rows in (("eval", evals), ("calib", calib)):
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(name, len(rows), sum(len(r["request"]["questions"]) for r in rows), "questions")


main()
