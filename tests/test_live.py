"""End to end against a running OpenJev server, whichever backend and wherever it runs:

    OPENJEV_LIVE_URL=http://127.0.0.1:8080 pytest tests/test_live.py -v

Set OPENJEV_API_KEY or OPENJEV_ORIGIN_SECRET too if the server wants one. Set OPENJEV_LIVE_GATEWAY=1 when a gateway
(such as codiv's) sits in front and strips `Server-Timing`. Run it after building an image or
before a cutover. Each check runs for the models the server lists in `/v1/models` (its own
model and the ones it passes on to other containers): the shared checks for both top models,
`pplx-decider-v1.3` and `diffusiongemma-26b`, the reading options and text generation for
DiffusionGemma, and a short check for each of the other models.
"""
import base64
import concurrent.futures
import json
import os
import pathlib

import httpx
import pytest

URL = os.environ.get("OPENJEV_LIVE_URL")
GATEWAY = os.environ.get("OPENJEV_LIVE_GATEWAY") == "1"
pytestmark = pytest.mark.skipif(not URL, reason="set OPENJEV_LIVE_URL to a running OpenJev server")

QUESTIONS = {
    "urgent": {"type": "noul", "instructions": "Does the customer need a reply within the hour?"},
    "team": {"type": "choice", "instructions": "Which team should handle it?",
             "criteria": {"outage": "service down", "billing": "charges, refunds", "feature": "requests, how-to"}},
    "tone": {"type": "score", "instructions": "How upset is the customer?", "criteria": ["calm", "annoyed", "furious"]},
}
STATE = "Everything is down and we have a demo with our biggest client at noon."
HOTDOG = "data:image/jpeg;base64," + base64.b64encode(
    (pathlib.Path(__file__).parent / "data" / "hotdog.jpg").read_bytes()).decode()


@pytest.fixture(scope="module")
def client():
    headers = {"Authorization": f"Bearer {os.environ['OPENJEV_API_KEY']}"} if os.environ.get("OPENJEV_API_KEY") else {}
    if os.environ.get("OPENJEV_ORIGIN_SECRET"):
        headers["X-Origin-Secret"] = os.environ["OPENJEV_ORIGIN_SECRET"]
    with httpx.Client(base_url=URL, headers=headers, timeout=300) as c:
        yield c


@pytest.fixture(scope="module")
def models(client):
    r = client.get("/v1/models")
    assert r.status_code == 200, r.text
    return {m["name"] for m in r.json()["models"]}


DECIDER, DGEMMA = "pplx-decider-v1.3", "diffusiongemma-26b"
OTHERS = ["d1-2b", "d1-3b", "clef-1.0", "clef-flash-1.0", "jevk5-0.3", "clm-v0.1", "laya-1.0", "verdict-1.4"]


@pytest.fixture(params=[DECIDER, DGEMMA])
def top(request, models):
    """Each of OpenJev 1.0's top models the server lists."""
    if request.param not in models:
        pytest.skip(f"the server does not serve {request.param}")
    return request.param


@pytest.fixture
def dgemma(models):
    if DGEMMA not in models:
        pytest.skip("the server does not serve DiffusionGemma")
    return DGEMMA


@pytest.fixture
def decider(models):
    if DECIDER not in models:
        pytest.skip("the server does not serve pplx-decider-v1.3")
    return DECIDER


def ask(client, questions=QUESTIONS, state=STATE, model=DECIDER, **extra):
    r = client.post("/v1/systemone", json={"model": model, "state": state, "questions": questions, **extra})
    assert r.status_code == 200, r.text
    assert GATEWAY or "server-timing" in r.headers
    return r.json()


def test_readme_example(client, top):
    a = ask(client, model=top)["answers"]
    assert a["urgent"]["noul"] > 0.5, a["urgent"]
    assert a["team"]["choice"] == "outage", a["team"]
    assert a["tone"]["score"] > 1.0, a["tone"]
    assert abs(sum(a["team"]["probabilities"].values()) - 1) < 1e-6


def test_image(client, top):
    qs = {"hotdog": {"type": "noul", "instructions": "The photo shows a hot dog"},
          "cat": {"type": "noul", "instructions": "The photo shows a cat"}}
    body = ask(client, qs, state="Look at the photo.", images=[HOTDOG], model=top)
    a = body["answers"]
    assert a["hotdog"]["noul"] > 0.8 and a["cat"]["noul"] < 0.2, a
    # the image's tokens are counted: a fixed 255 on DiffusionGemma, by size on pplx-decider-v1.3
    # (this 384 x 188 photo is 74)
    text_only = ask(client, qs, state="Look at the photo.", model=top)["usage"]["input_tokens"]
    assert body["usage"]["input_tokens"] >= text_only + 50, (body["usage"], text_only)


@pytest.mark.parametrize("extra", [{"steps": 4}, {"samples": 4}, {"sequential": True}])
def test_read_options(client, dgemma, extra):
    assert ask(client, model=dgemma, **extra)["answers"]["team"]["choice"] == "outage"


@pytest.mark.parametrize("extra", [{"steps": 4}, {"samples": 4}, {"sequential": True}, {"think": 256}])
def test_decider_refuses_read_options(client, decider, extra):
    r = client.post("/v1/systemone", json={"model": decider, "state": STATE, "questions": QUESTIONS, **extra})
    assert r.status_code == 400, r.text


def test_think(client, dgemma):
    body = ask(client, model=dgemma, think=256)
    assert body["usage"]["output_tokens"] > 0
    assert body["answers"]["team"]["choice"] == "outage"


def test_255_options(client, top):
    criteria = {f"opt{i}": f"option number {i}" for i in range(255)}
    p = ask(client, {"pick": {"type": "choice", "instructions": "Which option fits?", "criteria": criteria}}, model=top)
    p = p["answers"]["pick"]["probabilities"]
    assert len(p) == 255 and abs(sum(p.values()) - 1) < 1e-3


def test_many_questions(client, top):
    qs = {f"q{i}": {"type": "noul", "instructions": f"Is the number {i} even?"} for i in range(30)}
    assert len(ask(client, qs, state="Answer about numbers.", model=top)["answers"]) == 30


def test_latest(client, models):
    """openjev-latest and the Jev SDKs' names answer as the server's default model."""
    if "openjev-latest" not in models:
        pytest.skip("the server has no default model")
    for name in ("openjev-latest", "jev-latest"):
        r = client.post("/v1/systemone", json={"model": name, "state": STATE, "questions": QUESTIONS})
        assert r.status_code == 200 and r.json()["model"] != name, r.text


def test_decisions(client, top):
    r = client.post("/v1/decisions", json={"model": top, "input": STATE, "questions": [
        {"type": "predicate", "name": "urgent", "instructions": QUESTIONS["urgent"]["instructions"]},
        {"type": "choice", "name": "team", "instructions": QUESTIONS["team"]["instructions"],
         "choices": [{"value": v, "description": d} for v, d in QUESTIONS["team"]["criteria"].items()]},
        {"type": "score", "name": "tone", "instructions": QUESTIONS["tone"]["instructions"],
         "levels": [{"label": label} for label in QUESTIONS["tone"]["criteria"]]}]})
    assert r.status_code == 200, r.text
    urgent, team, tone = r.json()["answers"]
    assert urgent["probability"] > 0.5, urgent
    assert team["choice"] == "outage", team
    assert tone["score"] > 1.0 and [p["label"] for p in tone["probabilities"]] == ["calm", "annoyed", "furious"], tone
    r = client.post("/v1/decisions", json={"model": "nope", "input": STATE,
                                           "questions": [{"type": "predicate", "instructions": "x"}]})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error", r.text


def test_unknown_model(client):
    r = client.post("/v1/systemone", json={"model": "nope", "state": STATE, "questions": QUESTIONS})
    assert r.status_code == 400, r.text


def test_concurrent_reads(client, top):
    with concurrent.futures.ThreadPoolExecutor(32) as ex:
        codes = list(ex.map(lambda i: client.post("/v1/systemone", json={
            "model": top, "state": f"{STATE} (ticket {i})", "questions": QUESTIONS}).status_code, range(64)))
    assert codes == [200] * 64


def test_chat(client, dgemma):
    r = client.post("/v1/chat/completions", json={"model": dgemma, "max_tokens": 64,
                    "messages": [{"role": "user", "content": "What is 2+2? Answer with one number."}]})
    assert r.status_code == 200, r.text
    assert "4" in r.json()["choices"][0]["message"]["content"]


def test_chat_stream(client, dgemma):
    r = client.post("/v1/chat/completions", json={"model": dgemma, "max_tokens": 64, "stream": True,
                    "messages": [{"role": "user", "content": "Name a colour of the sky."}]})
    assert r.status_code == 200, r.text
    lines = [l for l in r.text.splitlines() if l.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    text = "".join((c["choices"][0]["delta"].get("content") or "")
                   for c in (json.loads(l[6:]) for l in lines[:-1]) if c.get("choices"))
    assert text.strip()


@pytest.mark.parametrize("model", OTHERS)
def test_other_model(client, models, model):
    if model not in models:
        pytest.skip(f"the server does not serve {model}")
    state = "I was charged twice this month."
    a = ask(client, state=state, model=model)["answers"]
    assert a["team"]["choice"] == "billing", a["team"]
    assert abs(sum(a["team"]["probabilities"].values()) - 1) < 1e-6
