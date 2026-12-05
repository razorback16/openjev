"""Offline tests for the other backends (Laya, Verdict, CLM, JevK5, Clef): stubbed models, the real API."""
import base64
import io
import json
import math
import sys
import time
import zlib
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from openjev import encoders
from openjev.api import create_app
from openjev.config import Settings, parse_routes, served_models
from openjev.encoders import ClefEngine, ClmEngine, EncoderEngine, JevK5Engine, VerdictEngine, verdict_prompt

REQUEST = {
    "state": "I was charged twice this month.",
    "model": "laya-1.0",
    "questions": {
        "team": {"type": "choice", "instructions": "Which team should handle it?",
                 "criteria": {"outage": "service down", "billing": "charges, refunds", "feature": None}},
        "tone": {"type": "score", "instructions": "How upset is the customer?", "criteria": ["calm", "annoyed", "furious"]},
        "urgent": {"type": "noul", "instructions": "Does the customer need a reply within the hour?"},
    },
}


class FakeEngine(EncoderEngine):
    model_name = "laya-1.0"

    def load(self):
        self.reads = []

    def read_batch(self, state, qs):
        self.reads.append((state, qs))
        # the second option 70%, the rest share 30%
        out = []
        for q in qs:
            n = len(q["choices"])
            p = [0.3 / (n - 1)] * n
            p[1] = 0.7
            out.append(p)
        return out, 99


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(encoders.ENGINES, "laya", FakeEngine)
    with TestClient(create_app(Settings(backend="laya", warmup=False))) as c:
        yield c


def test_answers_in_jevs_shapes(client):
    r = client.post("/v1/systemone", json=REQUEST)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "laya-1.0"
    assert body["usage"] == {"input_tokens": 99, "output_tokens": 0}
    a = body["answers"]
    assert list(a) == ["team", "tone", "urgent"]
    assert a["team"]["choice"] == "billing"
    assert a["team"]["probabilities"]["billing"] == pytest.approx(0.7)
    assert a["tone"]["score"] == pytest.approx(0.15 * 0 + 0.7 * 1 + 0.15 * 2)
    assert a["tone"]["legend"] == {"0": "calm", "1": "annoyed", "2": "furious"}
    assert a["urgent"] == {"type": "noul", "noul": pytest.approx(0.3)}  # P(yes) is the first option


def test_server_timing_counts_the_read(client):
    timing = client.post("/v1/systemone", json=REQUEST).headers["server-timing"]
    assert timing.startswith("model;dur=")


def test_typesafe_sdk_default_model_is_accepted(client):
    from typesafe_sdk import TypeSafeClient

    sdk = TypeSafeClient(api_key="x", base_url="http://testserver", http_client=client)
    r = sdk.system_one(REQUEST["state"], REQUEST["questions"])
    assert r.choices["team"].choice == "billing"


def test_models_and_unknown_model(client):
    assert [m["name"] for m in client.get("/v1/models").json()["models"]] == ["laya-1.0"]
    r = client.post("/v1/systemone", json=dict(REQUEST, model="openjev-latest"))
    assert r.status_code == 400
    assert r.json()["detail"]["message"] == "Unknown model: openjev-latest"


def test_no_text_generation(client):
    r = client.post("/v1/chat/completions", json={"model": "diffusiongemma-26b", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 404


@pytest.mark.parametrize("extra", [{"steps": 2}, {"samples": 4}, {"think": 64}, {"sequential": True},
                                   {"images": ["data:image/png;base64,iVBORw0KGgo="]}])
def test_read_options_are_refused(client, extra):
    r = client.post("/v1/systemone", json=dict(REQUEST, **extra))
    assert r.status_code == 400
    assert "does not support" in r.json()["detail"]


def test_options_left_at_their_defaults_are_fine(client):
    r = client.post("/v1/systemone", json=dict(REQUEST, steps=1, samples=1, think=0, sequential=False))
    assert r.status_code == 200


def test_one_option_and_one_level_need_no_read(client):
    q = {"only": {"type": "choice", "criteria": {"yes": None}}, "lvl": {"type": "score", "criteria": ["one"]}}
    r = client.post("/v1/systemone", json=dict(REQUEST, questions=q))
    assert r.json()["answers"]["only"]["probabilities"] == {"yes": 1.0}
    assert r.json()["usage"]["input_tokens"] == 0
    assert client.app.state.engine.reads == []


def test_many_questions_are_read_in_batches(client):
    q = {f"n{i}": {"type": "noul", "instructions": "x"} for i in range(40)}
    r = client.post("/v1/systemone", json=dict(REQUEST, questions=q))
    assert list(r.json()["answers"]) == list(q)
    assert [len(qs) for _, qs in client.app.state.engine.reads] == [16, 16, 8]
    assert r.json()["usage"]["input_tokens"] == 3 * 99


def test_warmup_reads_before_serving(monkeypatch):
    monkeypatch.setitem(encoders.ENGINES, "laya", FakeEngine)
    with TestClient(create_app(Settings(backend="laya"))) as c:
        assert [len(qs) for _, qs in c.app.state.engine.reads] == [3]


def test_limits(client):
    many = {"c": {"type": "choice", "criteria": {f"o{i}": None for i in range(256)}}}
    assert client.post("/v1/systemone", json=dict(REQUEST, questions=many)).json() == {
        "detail": "Too many choices. Must have at most 255 choices."}
    empty = {"c": {"type": "choice", "criteria": {}}}
    assert client.post("/v1/systemone", json=dict(REQUEST, questions=empty)).status_code == 400


def test_routes_forward_other_models(monkeypatch):
    monkeypatch.setenv("OPENJEV_MODEL_ROUTES", "verdict-1.4=http://verdict:8080/, laya-1.0=http://laya:8080")
    monkeypatch.setitem(encoders.ENGINES, "laya", FakeEngine)
    seen = []

    def handler(req):
        seen.append(req)
        time.sleep(0.002)  # long enough to show up in Server-Timing
        return httpx.Response(200, json={"model": "verdict-1.4", "answers": {}, "usage": {}})

    with TestClient(create_app(Settings(backend="laya", origin_secret="s", warmup=False))) as c:
        c.app.state.routes = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        names = [m["name"] for m in c.get("/v1/models", headers={"x-origin-secret": "s"}).json()["models"]]
        assert names == ["laya-1.0", "verdict-1.4"]  # its own model is not listed twice
        r = c.post("/v1/systemone", json=dict(REQUEST, model="verdict-1.4"), headers={"x-origin-secret": "s"})
        assert r.json()["model"] == "verdict-1.4"
        assert not r.headers["server-timing"].startswith("model;dur=0.0,")
        assert str(seen[0].url) == "http://verdict:8080/v1/systemone"
        assert seen[0].headers["x-origin-secret"] == "s"
        # its own model is answered here, not forwarded
        assert c.post("/v1/systemone", json=REQUEST, headers={"x-origin-secret": "s"}).json()["model"] == "laya-1.0"
        assert len(seen) == 1
        # an unreachable route is a 503, like an unreachable vLLM
        c.app.state.routes = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("x"))))
        assert c.post("/v1/systemone", json=dict(REQUEST, model="verdict-1.4"), headers={"x-origin-secret": "s"}).status_code == 503


def test_chat_is_forwarded_to_the_container_serving_diffusiongemma(monkeypatch):
    # pplx-decider-v1.3 in front of a DiffusionGemma container: one :8080 for both models
    monkeypatch.setenv("OPENJEV_MODEL_ROUTES", "openjev-0.1=http://dg:8080,diffusiongemma-26b=http://dg:8080")
    monkeypatch.setitem(encoders.ENGINES, "laya", FakeEngine)
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, content=b'data: {"x":1}\n\ndata: [DONE]\n\n',
                              headers={"content-type": "text/event-stream"})

    with TestClient(create_app(Settings(backend="laya", origin_secret="s", warmup=False))) as c:
        c.app.state.routes = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        models = {m["name"]: m for m in c.get("/v1/models", headers={"x-origin-secret": "s"}).json()["models"]}
        assert "DiffusionGemma" in models["diffusiongemma-26b"]["description"]
        assert "openjev-0.1" not in models  # routed, so old clients still reach it, but not listed
        body = {"model": "diffusiongemma-26b", "messages": [{"role": "user", "content": "hi"}], "stream": True}
        r = c.post("/v1/chat/completions", json=body, headers={"x-origin-secret": "s"})
        assert r.status_code == 200 and r.text.endswith("data: [DONE]\n\n")
        assert r.headers["content-type"].startswith("text/event-stream")
        assert str(seen[0].url) == "http://dg:8080/v1/chat/completions"
        assert seen[0].headers["x-origin-secret"] == "s"
        r = c.post("/v1/chat/completions", json=dict(body, model="laya-1.0"), headers={"x-origin-secret": "s"})
        assert r.status_code == 404 and len(seen) == 1


def test_no_chat_route_without_a_text_model(monkeypatch):
    monkeypatch.setitem(encoders.ENGINES, "laya", FakeEngine)
    with TestClient(create_app(Settings(backend="laya", warmup=False))) as c:
        assert c.post("/v1/chat/completions", json={}).status_code in (404, 405)


def test_diffusiongemma_backend_name(monkeypatch):
    # its 0.7 name, vllm, still works
    monkeypatch.setenv("OPENJEV_BACKEND", "diffusiongemma")
    assert Settings().backend == "vllm"
    monkeypatch.setenv("OPENJEV_BACKEND", "vllm")
    assert Settings().backend == "vllm"


def test_parse_routes():
    assert parse_routes("") == {}
    assert parse_routes("a=http://x/, b = http://y") == {"a": "http://x", "b": "http://y"}
    with pytest.raises(ValueError):
        parse_routes("a")


def test_verdict_prompt_matches_upstream_contract():
    # core/formatting.py of Verdict-open-jev: labels first, then the text
    q = {"type": "choice", "instructions": "Which team?", "choices": [("outage", "service down"), ("sales", "")]}
    assert verdict_prompt(q, "ctx") == (
        "<<LABEL>>It is service down<<LABEL>>It is sales<<LABEL>>insufficient evidence<<SEP>>Question: Which team?\n\nContext:\nctx", 3)
    q = {"type": "score", "instructions": "How bad?", "choices": [("0", "low"), ("1", "high")]}
    assert verdict_prompt(q, "ctx")[0].startswith("<<LABEL>>low (Value: 0.0)<<LABEL>>high (Value: 1.0)<<LABEL>>")
    q = {"type": "noul", "instructions": "It is urgent", "choices": []}
    assert verdict_prompt(q, "ctx") == (
        ("<<LABEL>>true: It is urgent<<LABEL>>false: not It is urgent<<LABEL>>insufficient evidence"
         "<<SEP>>Context:\nctx\n\nEvaluate proposition: It is urgent"), 3)


def test_verdict_read_calibrates_and_drops_abstention():
    torch = pytest.importorskip("torch")

    class Tok:
        def __call__(self, prompts, **kw):
            n = len(prompts)
            return _Batch({"input_ids": torch.ones(n, 4, dtype=torch.long), "attention_mask": torch.ones(n, 4, dtype=torch.long)})

    class _Batch(dict):
        def to(self, device):
            return self

    class Model:
        def __call__(self, **kw):
            logits = torch.full((2, 25), -100.0)
            logits[0, :3] = torch.tensor([2.0, 0.0, 5.0])  # noul: true, false, abstain
            logits[1, :4] = torch.tensor([1.0, 3.0, 0.0, 0.0])
            return type("O", (), {"logits": logits})

    eng = VerdictEngine.__new__(VerdictEngine)
    eng.torch, eng.device, eng.tok, eng.model = torch, "cpu", Tok(), Model()
    eng.temperature, eng.per_k = 2.0, {3: 1.0}
    qs = [{"type": "noul", "instructions": "x", "choices": [("yes", ""), ("no", "")]},
          {"type": "choice", "instructions": "y", "choices": [("a", ""), ("b", ""), ("c", "")]}]
    eng.s = Settings()
    probs, tokens = eng.read("state", qs)
    assert tokens == 8
    # k=3 uses its own temperature (1.0); the abstention's mass is renormalized away
    assert probs[0] == pytest.approx([1 / (1 + math.exp(-2.0)), 1 / (1 + math.exp(2.0))])
    # k=4 has no entry, so the global temperature (2.0) applies
    e = [math.exp(v / 2.0) for v in (1.0, 3.0, 0.0)]
    assert probs[1] == pytest.approx([v / sum(e) for v in e])


# CLM: a real clm Engine and a real (tiny) head checkpoint; only the vLLM embedder is stubbed.
CLM_DIM = 16


class StubEmbedder:
    """Texts that mention a charge, a true statement or fury all embed to one vector; every
    other text to its own. With the state and action heads sharing weights, those options
    score highest against a state about a charge."""

    def __init__(self, workers, url, model, **kw):
        self.url, self.model = url, model

    def embed(self, texts):
        import numpy as np

        def vec(t):
            hot = any(w in t for w in ("charg", "true:", "furious"))
            v = np.random.default_rng(0 if hot else zlib.crc32(t.encode())).standard_normal(CLM_DIM)
            return (v / np.linalg.norm(v)).astype("float32")

        return np.stack([vec(t) for t in texts]), 7 * len(texts)


@pytest.fixture
def clm_engine(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("clm")
    from clm.heads import make_head

    # a fixed head: random weights from whatever state torch's generator is left in by the imports
    # before it made "furious" and P(true) fall short of 0.9 on some runs
    with torch.random.fork_rng():
        torch.manual_seed(0)
        head = make_head(width=32, depth=2, proj=8, hidden=CLM_DIM)
    path = tmp_path / "head.pt"
    torch.save({"state_head": head.state_dict(), "action_head": head.state_dict(), "logit_scale": math.log(100.0),
                "cfg": {"width": 32, "depth": 2, "projection_dim": 8, "hidden_size": CLM_DIM}}, path)
    monkeypatch.setattr(encoders, "_left_truncating_embedder", lambda: StubEmbedder)
    return Settings(backend="clm", clm_head=str(path), clm_cache="0", device="cpu", warmup=False)


def test_clm_answers_in_the_callers_option_order(monkeypatch, clm_engine):
    monkeypatch.setitem(encoders.ENGINES, "clm", ClmEngine)
    with TestClient(create_app(clm_engine)) as c:
        engine = c.app.state.engine
        calls = []
        answer = engine.clm.answer
        monkeypatch.setattr(engine.clm, "answer", lambda *a, **kw: calls.append(a) or answer(*a, **kw))
        r = c.post("/v1/systemone", json=dict(REQUEST, model="clm-v0.1"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "clm-v0.1"
    a = body["answers"]
    assert a["team"]["choice"] == "billing"
    assert list(a["team"]["probabilities"]) == ["outage", "billing", "feature"]
    assert a["tone"]["probabilities"]["2"] > 0.9  # "furious"
    assert a["urgent"]["noul"] > 0.9  # P(true)
    assert len(calls) == 1  # all three questions in one read
    # a state per question, and every option
    assert body["usage"]["input_tokens"] == 7 * (3 + 3 + 3 + 2)


def test_clm_unreachable_vllm_is_a_503(monkeypatch, clm_engine):
    from clm.embedder import EmbedderError

    monkeypatch.setitem(encoders.ENGINES, "clm", ClmEngine)
    with TestClient(create_app(clm_engine)) as c:
        def down(texts):
            raise EmbedderError("embedder unreachable at http://127.0.0.1:8000/v1/embeddings")

        c.app.state.engine.clm.embedder.embed = down
        assert c.post("/v1/systemone", json=dict(REQUEST, model="clm-v0.1")).status_code == 503


def test_instructions_are_kept_as_given():
    eng = ClmEngine.__new__(ClmEngine)
    qs, _ = eng.build_schema({"q": {"type": "noul", "instructions": {"check": "urgent"}}})
    assert qs[0]["raw_instructions"] == {"check": "urgent"}  # clm and jevk5 render it themselves
    assert qs[0]["instructions"] == '{"check": "urgent"}'  # Laya and Verdict read text


def test_clm_model_is_listed():
    name, names, listed = served_models("clm")
    assert name == "clm-v0.1" and "jev-latest" in names and listed[0]["name"] == "clm-v0.1"


def test_clm_embedder_truncates_from_the_left(monkeypatch):
    pytest.importorskip("clm")
    import requests

    sent = []

    class Response:
        status_code = 200

        def json(self):
            return {"data": [{"index": 0, "embedding": [3.0, 4.0]}], "usage": {"prompt_tokens": 5}}

    monkeypatch.setattr(requests.Session, "post", lambda self, url, json=None, **kw: sent.append(json) or Response())
    emb = encoders._left_truncating_embedder()(4, url="http://x/v1/embeddings", model="qwen3-8b", max_tokens=2048)
    vecs, tokens = emb.embed(["a long state"])
    assert sent[0]["truncation_side"] == "left" and sent[0]["truncate_prompt_tokens"] == 2048
    assert vecs[0].tolist() == pytest.approx([0.6, 0.8]) and tokens == 5


# JevK5: jevk5's real prompt and many-option readout; vLLM is a stub that prefers the letter B.
LETTER_LOGPROBS = {"A": -2.0, "B": -0.5, "C": -3.0}  # every other letter -6


class StubVllm:
    def __init__(self, status=200):
        self.status, self.completions = status, []

    def __call__(self, req):
        body = json.loads(req.content)
        if req.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1000 + ord(body["prompt"])]})
        self.completions.append(body)
        if self.status is None:
            raise httpx.ConnectError("refused")
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "This model's maximum context length is 16384 tokens."}})
        top = {f"token_id:{i}": LETTER_LOGPROBS.get(chr(i - 1000), -6.0) for i in body["logprob_token_ids"]}
        return httpx.Response(200, json={"choices": [{"logprobs": {"top_logprobs": [top]}}], "usage": {"prompt_tokens": 100}})


@pytest.fixture
def jevk5_client(monkeypatch):
    pytest.importorskip("jevk5")
    stub = StubVllm()
    monkeypatch.setattr(encoders, "jevk5_config", lambda model: {"temperature": 2.0, "knockout_temperature": 0.93})
    client = httpx.Client
    monkeypatch.setattr(encoders.httpx, "Client", lambda **kw: client(
        transport=httpx.MockTransport(lambda req: stub(req)), base_url=kw["base_url"]))
    monkeypatch.setitem(encoders.ENGINES, "jevk5", JevK5Engine)
    with TestClient(create_app(Settings(backend="jevk5", warmup=False))) as c:
        c.stub = stub
        yield c


def softmax_t(logprobs, t=2.0):
    w = [math.exp(v / t) for v in logprobs]
    return [v / sum(w) for v in w]


def test_jevk5_reads_letters_under_its_temperature(jevk5_client):
    r = jevk5_client.post("/v1/systemone", json=dict(REQUEST, model="jevk5-0.3"))
    assert r.status_code == 200, r.text
    body = r.json()
    a = body["answers"]
    # B is the second option: billing, "annoyed", and false for a noul (A is true)
    assert a["team"]["choice"] == "billing"
    assert list(a["team"]["probabilities"].values()) == pytest.approx(softmax_t([-2.0, -0.5, -3.0]))
    assert a["tone"]["probabilities"]["1"] == pytest.approx(softmax_t([-2.0, -0.5, -3.0])[1])
    assert a["urgent"]["noul"] == pytest.approx(softmax_t([-2.0, -0.5])[0])
    assert body["usage"]["input_tokens"] == 300  # one pass per question
    sent = jevk5_client.stub.completions
    assert sorted(len(b["logprob_token_ids"]) for b in sent) == [2, 3, 3]
    assert all(b["max_tokens"] == 1 and b["add_special_tokens"] is False for b in sent)
    # jevk5's prompt: the chat template with thinking off, the decision as JSON
    assert sent[0]["prompt"].startswith("<|im_start|>system\nApply the supplied criterion")
    assert sent[0]["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert '"evidence": "I was charged twice this month."' in sent[0]["prompt"]


def test_jevk5_reads_more_than_16_options_in_passes(jevk5_client):
    q = {"c": {"type": "choice", "instructions": "Which?", "criteria": {f"o{i}": f"option {i}" for i in range(20)}}}
    r = jevk5_client.post("/v1/systemone", json=dict(REQUEST, model="jevk5-0.3", questions=q))
    p = r.json()["answers"]["c"]["probabilities"]
    assert list(p) == [f"o{i}" for i in range(20)] and sum(p.values()) == pytest.approx(1.0)
    assert len(jevk5_client.stub.completions) == 3  # two groups of 10, then a final
    assert r.json()["usage"]["input_tokens"] == 300


def test_jevk5_knockout_uses_the_checkpoints_temperature(jevk5_client, monkeypatch):
    import jevk5.prompt

    seen = []
    spread = jevk5.prompt.spread
    monkeypatch.setattr(jevk5.prompt, "spread", lambda *a: seen.append(a[2:]) or spread(*a))
    q = {"c": {"type": "choice", "instructions": "Which?", "criteria": {f"o{i}": None for i in range(20)}}}
    assert jevk5_client.post("/v1/systemone", json=dict(REQUEST, model="jevk5-0.3", questions=q)).status_code == 200
    assert seen == [("knockout", 0.93)]


def test_jevk5_model_rejection_is_a_400(jevk5_client):
    jevk5_client.stub.status = 400
    r = jevk5_client.post("/v1/systemone", json=dict(REQUEST, model="jevk5-0.3"))
    assert r.status_code == 400
    assert "maximum context length" in json.dumps(r.json())


def test_jevk5_unreachable_vllm_is_a_503(jevk5_client):
    jevk5_client.stub.status = None
    assert jevk5_client.post("/v1/systemone", json=dict(REQUEST, model="jevk5-0.3")).status_code == 503


# Clef: Cloudflare's joint_schema_model and vLLM stubbed with their contracts as ClefEngine uses them.
class StubClefModule:
    """encode_record lists a choice's options sorted by name, as question_options does."""

    def __init__(self):
        self.records = []

    def encode_record(self, tokenizer, record, max_length, processor=None):
        if len(json.dumps(record["questions"])) > max_length:
            raise ValueError(f"schema requires 9999 tokens before state; maximum is {max_length}")
        self.records.append(record)
        questions = []
        for qid, q in record["questions"].items():
            if q["type"] == "noul":
                ids = ("true", "false")
            elif q["type"] == "choice":
                ids = tuple(sorted(str(k) for k in q["criteria"]))
            else:
                ids = tuple(str(i) for i in range(len(q["criteria"])))
            questions.append(SimpleNamespace(question_id=qid, question_type=0, question_span=(0, 1),
                                             option_spans=tuple((i, i + 1) for i in range(len(ids))), option_ids=ids))
        return SimpleNamespace(input_ids=(0,) * 42, questions=tuple(questions))


class StubAsyncLLM:
    """The pooler's output: every option logit of every question, in order. Each option gets the
    log of a fixed probability, by option id, so the order the logits come in is checked."""
    P = {"billing": 0.6, "outage": 0.3, "feature": 0.1, "true": 0.8, "false": 0.2, "0": 0.1, "1": 0.2, "2": 0.7}

    def __init__(self, stub):
        self.stub, self.params = stub, []

    async def encode(self, prompt, params, request_id, priority=0):
        import torch

        self.params.append(params)
        ids = [i for q in self.stub.records[-1]["questions"].values() for i in StubClefModule.option_ids(q)]
        yield SimpleNamespace(outputs=SimpleNamespace(data=torch.log(torch.tensor([self.P[i] for i in ids]))))

    def shutdown(self):
        pass


def _option_ids(q):
    if q["type"] == "noul":
        return ["true", "false"]
    if q["type"] == "choice":
        return sorted(str(k) for k in q["criteria"])
    return [str(i) for i in range(len(q["criteria"]))]


StubClefModule.option_ids = staticmethod(_option_ids)


@pytest.fixture
def clef_client(monkeypatch):
    pytest.importorskip("torch")
    # vLLM's PoolingParams, as far as ClefEngine uses it (vLLM itself is only in the image)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(PoolingParams=SimpleNamespace))
    stub = StubClefModule()

    class StubClef(ClefEngine):
        async def start(self):
            self.jsm, self.tok, self.processor, self.engine = stub, None, None, StubAsyncLLM(stub)
            self.pad_ids = frozenset()

    monkeypatch.setitem(encoders.ENGINES, "clef", StubClef)
    with TestClient(create_app(Settings(backend="clef", warmup=False, clef_max_tokens=2000))) as c:
        c.stub = stub
        yield c


def test_clef_answers_in_the_callers_option_order(clef_client):
    r = clef_client.post("/v1/systemone", json=dict(REQUEST, model="clef-1.0"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "clef-1.0"
    assert body["usage"] == {"input_tokens": 42, "output_tokens": 0}
    a = body["answers"]
    assert list(a["team"]["probabilities"]) == ["outage", "billing", "feature"]
    assert a["team"]["probabilities"] == {"outage": pytest.approx(0.3), "billing": pytest.approx(0.6),
                                          "feature": pytest.approx(0.1)}
    assert a["team"]["choice"] == "billing"
    assert a["tone"]["score"] == pytest.approx(0.2 + 2 * 0.7)
    assert a["urgent"]["noul"] == pytest.approx(0.8)  # P(true)
    # one read for all three questions, under the caller's ids and with the instructions as sent
    (record,) = clef_client.stub.records
    assert list(record["questions"]) == ["team", "tone", "urgent"]
    assert record["questions"]["team"]["instructions"] == "Which team should handle it?"
    (params,) = clef_client.app.state.engine.engine.params
    assert params.task == "token_classify"
    assert params.extra_kwargs["clef_questions"][0] == [0, [0, 1], [[0, 1], [1, 2], [2, 3]]]
    assert params.extra_kwargs["clef_length"] == 42


def test_clef_takes_images(clef_client):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGBA", (4, 3)).save(buf, "PNG")
    image = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    r = clef_client.post("/v1/systemone", json=dict(REQUEST, model="clef-1.0", images=[image]))
    assert r.status_code == 200, r.text
    (sent,) = clef_client.stub.records[0]["images"]
    assert sent.size == (4, 3) and sent.mode == "RGB"


def test_clef_corrupt_image_is_a_400(clef_client):
    image = "data:image/png;base64," + base64.b64encode(b"not an image").decode()
    r = clef_client.post("/v1/systemone", json=dict(REQUEST, model="clef-1.0", images=[image]))
    assert r.status_code == 400, r.text
    assert "could not read an image" in r.json()["detail"]
    assert not clef_client.stub.records


def test_clef_vllm_prompt_collapses_image_runs():
    from openjev.clef_plugin import vllm_prompt

    p = vllm_prompt((1, 2, 9, 9, 9, 3, 9, 9, 4), {9}, ["im1", "im2"])
    assert p == {"prompt_token_ids": [1, 2, 9, 3, 9, 4], "multi_modal_data": {"image": ["im1", "im2"]}}
    assert vllm_prompt((1, 2), {9}, None) == {"prompt_token_ids": [1, 2]}


def test_clef_schema_over_the_context_is_a_400(clef_client):
    q = {"c": {"type": "choice", "instructions": "Which?", "criteria": {f"o{i}": "x" * 50 for i in range(60)}}}
    r = clef_client.post("/v1/systemone", json=dict(REQUEST, model="clef-1.0", questions=q))
    assert r.status_code == 400
    assert "maximum is 2000" in json.dumps(r.json())


def test_clef_models_are_listed():
    assert served_models("clef")[0] == "clef-1.0"
    assert served_models("clef-flash")[0] == "clef-flash-1.0"
    assert encoders.ENGINES["clef"].checkpoint == "simonlehmann/clef-NVFP4"
    assert encoders.ENGINES["clef-flash"].checkpoint == "alpha-x-ai/clef-flash-NVFP4"


def test_clef_schema_layout():
    from openjev.clef_plugin import schema_layout

    q = SimpleNamespace(question_type=1, question_span=(5, 9), option_spans=((10, 12), (13, 15)))
    assert schema_layout(SimpleNamespace(questions=(q,))) == [[1, [5, 9], [[10, 12], [13, 15]]]]


# ------------------------------------------------------------------- pplx-decider-v1.3 (Decider)

class StubDeciderProtocol:
    """pplx_decider.protocol as far as DeciderEngine uses it: plan() makes one sequence per
    question (separate mode) of 10 tokens plus one per option, every token the question's index,
    and keeps the requests."""

    class RequestError(ValueError):
        pass

    class LengthError(ValueError):
        pass

    def __init__(self):
        self.requests = []

    def plan(self, request, max_length, mode):
        import torch

        self.requests.append(request)
        if mode == "isolated":  # one sequence: 4 state tokens, then each question's block
            keys, counts, ids, markers = [], [], [-1] * 4, []
            for index, (key, q) in enumerate(request["questions"].items()):
                keys.append(key)
                counts.append(2 if q["type"] == "noul" else len(q["criteria"]))
                ids += [index] * 3
                markers.append(len(ids) - 1)
            return [SimpleNamespace(keys=tuple(keys), counts=tuple(counts), length=len(ids),
                                    input_ids=torch.tensor(ids), markers=torch.tensor(markers))]
        assert mode == "separate"
        out = []
        for index, (key, q) in enumerate(request["questions"].items()):
            count = 2 if q["type"] == "noul" else len(q["criteria"])
            length = 10 + count
            if length > max_length:
                raise self.LengthError(f"Question {key!r} needs {length} tokens")
            out.append(SimpleNamespace(keys=(key,), counts=(count,), length=length,
                                       input_ids=torch.full((length,), index)))
        return out


class StubDeciderLLM:
    """Readout logits whose softmax at temperature 2 is a fixed distribution for each of
    REQUEST's questions, in Decider's option order (a noul's false first)."""
    P = [[0.3, 0.6, 0.1], [0.1, 0.2, 0.7], [0.2, 0.8]]

    def __init__(self):
        self.params, self.prompts = [], []

    async def encode(self, prompt, params, request_id, priority=0):
        import torch

        self.params.append(params)
        self.prompts.append(prompt)

        def row(index):
            logits = torch.full((255,), -50.0)
            if index >= 0:
                p = self.P[index]
                logits[:len(p)] = 2 * torch.log(torch.tensor(p))
            return logits

        ids = prompt["prompt_token_ids"]
        if params.task == "token_classify":  # a row at every token
            yield SimpleNamespace(outputs=SimpleNamespace(data=torch.stack([row(i) for i in ids])))
        else:
            yield SimpleNamespace(outputs=SimpleNamespace(data=row(ids[0])))

    def shutdown(self):
        pass


@pytest.fixture(params=["separate"])
def decider_client(monkeypatch, request):
    pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(PoolingParams=SimpleNamespace))
    proto = StubDeciderProtocol()

    class StubDecider(encoders.DeciderEngine):
        async def start(self):
            self.proto, self.encoder, self.engine = proto, proto, StubDeciderLLM()
            self.temperature, self.pad_ids = 2.0, frozenset()

    monkeypatch.setitem(encoders.ENGINES, "decider", StubDecider)
    settings = Settings(backend="decider", warmup=False, decider_max_tokens=100, decider_mode=request.param)
    with TestClient(create_app(settings)) as c:
        c.proto = proto
        yield c


def test_decider_reads_each_question_on_its_own(decider_client):
    r = decider_client.post("/v1/systemone", json=dict(REQUEST, model="pplx-decider-v1.3"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "pplx-decider-v1.3"
    assert body["usage"] == {"input_tokens": 13 + 13 + 12, "output_tokens": 0}
    a = body["answers"]
    assert a["team"]["probabilities"] == {"outage": pytest.approx(0.3), "billing": pytest.approx(0.6),
                                          "feature": pytest.approx(0.1)}
    assert a["tone"]["score"] == pytest.approx(0.2 + 2 * 0.7)
    assert a["urgent"]["noul"] == pytest.approx(0.8)  # Decider's [false, true] read back as P(true)
    engine = decider_client.app.state.engine.engine
    assert len(engine.params) == 3 and all(p.task == "classify" and not p.use_activation for p in engine.params)
    (sent,) = decider_client.proto.requests
    assert sent["questions"]["team"] == {"type": "choice", "instructions": "Which team should handle it?",
                                         "criteria": REQUEST["questions"]["team"]["criteria"]}
    assert sent["questions"]["urgent"]["criteria"] == {}  # Decider's own defaults


@pytest.mark.parametrize("decider_client", ["isolated"], indirect=True)
def test_decider_isolated_reads_the_state_once(decider_client):
    r = decider_client.post("/v1/systemone", json=dict(REQUEST, model="pplx-decider-v1.3"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["usage"] == {"input_tokens": 4 + 3 * 3, "output_tokens": 0}
    a = body["answers"]
    assert a["team"]["probabilities"]["billing"] == pytest.approx(0.6)
    assert a["tone"]["score"] == pytest.approx(0.2 + 2 * 0.7)
    assert a["urgent"]["noul"] == pytest.approx(0.8)
    (params,) = decider_client.app.state.engine.engine.params  # one sequence, read at its markers
    assert params.task == "token_classify"


def test_decider_missing_local_checkpoint_fails_clearly():
    import asyncio

    engine = encoders.DeciderEngine(Settings(backend="decider", decider_model="/models/not-made-yet"))
    with pytest.raises(ValueError, match="scripts/decider"):
        asyncio.run(engine.start())


def test_decider_mode_defaults_to_isolated(monkeypatch):
    monkeypatch.delenv("OPENJEV_DECIDER_MODE", raising=False)
    assert Settings().decider_mode == "isolated"
    monkeypatch.setenv("OPENJEV_DECIDER_MODE", "separate")
    assert Settings().decider_mode == "separate"


def test_isolated_layout():
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from openjev.decider_isolated import build_layout

    S, M = 7, 9
    # a state of 4 tokens (its last the separator), questions of 3 and 2; then a one-question sequence
    ids = np.array([1, 2, 3, S, 4, 5, M, 6, M, 1, S, 2, 3, M])
    L = build_layout(ids, [0, 9, 14], S, M, False, "cpu")
    assert L.cu_seg.tolist() == [0, 4, 7, 9, 14] and L.block_seg.tolist() == [False, True, True, False]
    assert L.b_idx.tolist() == [4, 5, 6, 7, 8] and L.cu_b.tolist() == [0, 3, 5]
    assert L.b_ctx_seg.tolist() == [0, 0] and L.b_ctx_end.tolist() == [4, 4]  # both from the state
    assert L.cu_q_ctx.tolist() == [0, 5] and L.ctx_idx.tolist() == [0, 1, 2, 3] and L.cu_k_ctx.tolist() == [0, 4]
    # the convolution redoes each segment's first tokens: question 2's follow the state, not question 1
    fixes = dict(zip(L.fix_tok.tolist(), L.fix_prev.T.tolist()))
    assert fixes[7] == [3, 2, 1] and fixes[8] == [7, 3, 2] and fixes[0] == [14, 14, 14] and fixes[10] == [9, 14, 14]
    assert (L.pos_last + L.pos_off).tolist() == [4, 5, 6, 4, 5]
    assert build_layout(ids[9:], [0, 5], S, M, False, "cpu") is None  # one question: vLLM's own


def test_isolated_conv_in_pieces_matches_it_whole():
    """isolated_conv in small pieces gives what the whole-tensor version (its earlier form) gave."""
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from openjev.decider_isolated import build_layout, isolated_conv

    def whole(L, x, weight, bias):
        w, xf = weight.float(), x.float()
        out = F.conv1d(F.pad(xf.t()[None], (3, 0)), w[:, None, :], groups=w.shape[0])[0].t()
        padded = torch.cat([xf, xf.new_zeros(1, xf.shape[1])])
        acc = xf.index_select(0, L.fix_tok) * w[:, 3]
        for i in range(1, 4):
            acc += padded.index_select(0, L.fix_prev[i - 1]) * w[:, 3 - i]
        return F.silu(out.index_copy(0, L.fix_tok, acc) + bias.float()).to(x.dtype)

    S, M = 7, 9
    ids = np.array([1, 2, 3, S, 4, 5, M, 6, M, 1, S, 2, 3, M, 4, S, 5, M, 6, 6, M])
    L = build_layout(ids, [0, 9, 14, 21], S, M, False, "cpu")
    g = torch.Generator().manual_seed(0)
    x = torch.randn(len(ids), 16, generator=g).to(torch.bfloat16)
    weight, bias = torch.randn(16, 4, generator=g), torch.randn(16, generator=g)
    expected = whole(L, x, weight, bias)
    for chunk in (1, 2, 3, 5, 8, 64):
        assert torch.equal(isolated_conv(L, x, weight, bias, "silu", chunk=chunk), expected), chunk


def test_decider_answers_to_openjev_latest(decider_client):
    r = decider_client.post("/v1/systemone", json=dict(REQUEST, model="openjev-latest"))
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "pplx-decider-v1.3"
    names = [m["name"] for m in decider_client.get("/v1/models").json()["models"]]
    assert names[:2] == ["openjev-latest", "pplx-decider-v1.3"]


def test_decider_answers_to_its_old_name_without_listing_it(decider_client):
    r = decider_client.post("/v1/systemone", json=dict(REQUEST, model="openjev-1.0"))
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "pplx-decider-v1.3"
    assert "openjev-1.0" not in [m["name"] for m in decider_client.get("/v1/models").json()["models"]]


def test_decider_corrupt_image_is_a_400(decider_client):
    image = "data:image/png;base64," + base64.b64encode(b"not an image").decode()
    r = decider_client.post("/v1/systemone", json=dict(REQUEST, model="pplx-decider-v1.3", images=[image]))
    assert r.status_code == 400, r.text
    assert "could not read an image" in r.json()["detail"]
    assert not decider_client.proto.requests


def test_decider_question_over_the_context_is_a_400(decider_client):
    q = {"c": {"type": "choice", "instructions": "Which?", "criteria": {f"o{i}": "x" for i in range(95)}}}
    r = decider_client.post("/v1/systemone", json=dict(REQUEST, model="pplx-decider-v1.3", questions=q))
    assert r.status_code == 400
    assert "needs 105 tokens" in json.dumps(r.json())


def test_decider_refuses_steps(decider_client):
    r = decider_client.post("/v1/systemone", json=dict(REQUEST, model="pplx-decider-v1.3", steps=4))
    assert r.status_code == 400


def test_decider_protocol_is_the_checkpoints_own(tmp_path):
    src = tmp_path / "source" / "src" / "pplx_decider"
    src.mkdir(parents=True)
    (src / "__init__.py").write_text("raise ImportError('the reference model is not imported')\n")
    (src / "types.py").write_text("CODE = 'A'\n")
    (src / "protocol.py").write_text("from .types import CODE\nMARKER = '<|fim_suffix|>' + CODE\n")
    sys.modules.pop("openjev_pplx_decider", None)
    sys.modules.pop("openjev_pplx_decider.protocol", None)
    sys.modules.pop("openjev_pplx_decider.types", None)
    try:
        assert encoders.decider_protocol(tmp_path).MARKER == "<|fim_suffix|>A"
    finally:
        for name in ("openjev_pplx_decider", "openjev_pplx_decider.protocol", "openjev_pplx_decider.types"):
            sys.modules.pop(name, None)


def test_decider_plugin_accepts_format_2(monkeypatch, tmp_path):
    from openjev import decider_plugin

    seen = []

    class D3Config:
        @staticmethod
        def verify_and_update_model_config(model_config):
            decision = model_config.hf_config.decision_config
            if decision.get("format_version") != 1:
                raise ValueError("unsupported format_version")
            seen.append(dict(decision))

    models_config = SimpleNamespace(MODELS_CONFIG_MAP={"D3ForSequenceClassification": D3Config})
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.models"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    sys.modules["vllm.model_executor.models"].config = models_config
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.config", models_config)
    decider_plugin.accept_format_2()
    decider_plugin.accept_format_2()  # once only
    patched = models_config.MODELS_CONFIG_MAP["D3ForSequenceClassification"]
    assert patched.__mro__[1] is D3Config

    (tmp_path / "joint_config.json").write_text(json.dumps({"version": 4}))
    decision = {"format_version": 2, "codes": ["A"], "token_ids": [32]}
    mc = SimpleNamespace(model=str(tmp_path), hf_config=SimpleNamespace(decision_config=decision))
    patched.verify_and_update_model_config(mc)
    assert seen == [{**decision, "format_version": 1}]
    assert mc.hf_config.decision_config is decision  # restored

    (tmp_path / "joint_config.json").write_text(json.dumps({"version": 3}))
    with pytest.raises(ValueError, match="protocol version 4"):
        patched.verify_and_update_model_config(mc)
    # format 1 goes to vLLM's own check unchanged
    mc.hf_config.decision_config = {"format_version": 1}
    patched.verify_and_update_model_config(mc)
    assert seen[-1] == {"format_version": 1}


# ---------------------------------------------------------------------------- d1-2B and d1-3B (transformers)

D1_ANSWERS = {"team": {"type": "choice", "probabilities": {"billing": 0.6, "outage": 0.3, "feature": 0.1}},
              "tone": {"type": "score", "probabilities": {"2": 0.7, "0": 0.1, "1": 0.2}},
              "urgent": {"type": "noul", "noul": 0.8}}


class FakeD1Model:
    """The checkpoint's `system_one_batch`: answers each request, or fails as the real one does."""

    def __init__(self):
        self.calls = []

    def system_one_batch(self, requests):
        from openjev.d1 import TooLong

        self.calls.append(requests)
        for state, _, _ in requests:
            if state == "over the limit":
                raise TooLong(9001)
            if state == "bad":
                raise ValueError("question 'urgent': instructions must be text")
        return [{"answers": {k: D1_ANSWERS[k] for k in qs}, "usage": {"input_tokens": 111, "output_tokens": 0}}
                for _, qs, _ in requests]


def stub_d1(cls):
    class Stub(cls):
        def _load(self):
            self.model, self.torch = FakeD1Model(), SimpleNamespace(OutOfMemoryError=MemoryError)

    return Stub


@pytest.fixture
def d1_client(monkeypatch):
    from openjev.d1 import D1Engine

    monkeypatch.setitem(encoders.ENGINES, "d1", stub_d1(D1Engine))
    with TestClient(create_app(Settings(backend="d1", warmup=False))) as c:
        yield c


def test_d1_answers_in_the_callers_option_order(d1_client):
    r = d1_client.post("/v1/systemone", json=dict(REQUEST, model="d1-2b"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == "d1-2b"
    assert body["usage"] == {"input_tokens": 111, "output_tokens": 0}
    a = body["answers"]
    assert list(a["team"]["probabilities"]) == ["outage", "billing", "feature"]
    assert a["team"]["probabilities"]["billing"] == pytest.approx(0.6)
    assert a["tone"]["score"] == pytest.approx(0.2 + 2 * 0.7)
    assert a["urgent"]["noul"] == pytest.approx(0.8)
    (call,) = d1_client.app.state.engine.model.calls  # one read for all the questions
    ((state, questions, media),) = call
    assert questions["urgent"] == {"type": "noul", "criteria": {},
                                   "instructions": "Does the customer need a reply within the hour?"}
    assert media == []


def test_d1_reads_images_as_pictures(d1_client):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    r = d1_client.post("/v1/systemone", json=dict(REQUEST, model="d1-2b", images=[url]))
    assert r.status_code == 200, r.text
    ((_, _, media),) = d1_client.app.state.engine.model.calls[-1]
    assert [im.size for im in media] == [(8, 8)]


def test_d1_request_over_its_tokens_is_a_400(d1_client):
    r = d1_client.post("/v1/systemone", json=dict(REQUEST, model="d1-2b", state="over the limit"))
    assert r.status_code == 400, r.text
    assert "9001 tokens, more than the 8192 d1-2b reads at once" in r.text


def test_d1_checkpoint_refusals_are_400s(d1_client):
    r = d1_client.post("/v1/systemone", json=dict(REQUEST, model="d1-2b", state="bad"))
    assert r.status_code == 400, r.text
    assert "instructions must be text" in r.text


def test_d1_batches_up_to_its_token_budget():
    from openjev.d1 import D1Engine

    engine = D1Engine(Settings(backend="d1", d1_batch_tokens=100))
    short, long = ("x" * 30, {"q": {}}, []), ("x" * 600, {"q": {}}, [])  # costs 50 and 240
    assert engine._fill([short, short, short]) == [short, short]
    assert engine._fill([long, short]) == [long]  # a request over the budget is read alone


def test_d1_one_bad_request_does_not_fail_its_batch():
    import asyncio

    from openjev.d1 import D1Engine

    engine = stub_d1(D1Engine)(Settings(backend="d1", warmup=False))
    engine._load()

    async def run():
        loop = asyncio.get_running_loop()
        futs = [loop.create_future() for _ in range(3)]
        states = ["ok", "over the limit", "fine"]
        await asyncio.to_thread(engine._run, [((st, {"urgent": {}}, []), f, loop) for st, f in zip(states, futs)])
        return await asyncio.gather(*futs, return_exceptions=True)

    ok, too_long, fine = asyncio.run(run())
    assert ok["answers"]["urgent"]["noul"] == fine["answers"]["urgent"]["noul"] == 0.8
    assert "9001 tokens" in str(too_long)
    assert len(engine.model.calls) == 4  # the batch, then each request alone


def test_d1_3b_is_served_under_its_own_name(monkeypatch):
    from openjev.d1 import D13BEngine

    monkeypatch.setitem(encoders.ENGINES, "d1-3b", stub_d1(D13BEngine))
    with TestClient(create_app(Settings(backend="d1-3b", warmup=False))) as c:
        assert [m["name"] for m in c.get("/v1/models").json()["models"]] == ["d1-3b"]
        body = {"model": "d1-3b", "state": "x", "questions": {"urgent": {"type": "noul", "instructions": "?"}}}
        assert c.post("/v1/systemone", json=body).json()["model"] == "d1-3b"
        assert c.post("/v1/systemone", json=dict(body, model="d1-2b")).status_code == 400
        assert c.app.state.engine.max_tokens == 32768


def test_d1_model_setting(tmp_path):
    from openjev.d1 import D1Engine, checkpoint

    release = (D1Engine.repo, D1Engine.revision)
    assert checkpoint("", *release) == release
    assert checkpoint("me/d1-copy", *release) == ("me/d1-copy", None)
    assert checkpoint("me/d1-copy@abc123", *release) == ("me/d1-copy", "abc123")
    assert checkpoint(str(tmp_path), *release) == (str(tmp_path), None)


def test_d1_compile_setting_is_checked():
    with pytest.raises(ValueError, match="OPENJEV_D1_COMPILE"):
        Settings(d1_compile="sometimes")


def test_d1_2b_backend_name(monkeypatch):
    monkeypatch.setenv("OPENJEV_BACKEND", "d1-2b")
    assert Settings().backend == "d1"


def test_health_reports_each_routed_container(monkeypatch):
    """GET /health?routes=1 asks each routed container's /health once, without a read, and keeps
    the status code this container's own."""
    monkeypatch.setenv("OPENJEV_MODEL_ROUTES",
                       "diffusiongemma-26b=http://dg:8080,openjev-0.1=http://dg:8080,laya-1.0=http://laya:8080,"
                       "verdict-1.4=http://verdict:8080")
    monkeypatch.setitem(encoders.ENGINES, "d1", FakeEngine)
    seen = []

    def handler(req):
        seen.append(str(req.url))
        if req.url.host == "dg":
            return httpx.Response(503, json={"status": "engine_dead"})
        if req.url.host == "laya":
            raise httpx.ConnectError("x")
        return httpx.Response(200, json={"status": "ok"})

    with TestClient(create_app(Settings(backend="d1", origin_secret="s", warmup=False))) as c:
        c.app.state.routes = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        assert c.get("/health").json() == {"status": "ok"} and not seen  # plain healthcheck: no requests
        r = c.get("/health?routes=1")
        assert r.status_code == 200
        routes = r.json()["routes"]
        assert {m: v["status"] for m, v in routes.items()} == {
            "diffusiongemma-26b": "engine_dead", "openjev-0.1": "engine_dead",
            "laya-1.0": "unreachable", "verdict-1.4": "ok"}
        assert all(isinstance(v["ms"], int) for v in routes.values())
        assert sorted(seen) == ["http://dg:8080/health", "http://laya:8080/health", "http://verdict:8080/health"]


def test_exits_when_the_vllm_engine_dies():
    """A vLLM engine that died leaves the API server up: the watch exits the process, so the
    container's restart policy starts it again."""
    import asyncio

    from openjev.api import exit_when_engine_dies

    engine = SimpleNamespace(engine=SimpleNamespace(errored=False))
    codes = []

    async def run():
        watch = asyncio.create_task(exit_when_engine_dies(engine, interval=0.01, exit=codes.append))
        await asyncio.sleep(0.05)
        assert not codes and not watch.done()
        engine.engine.errored = True
        await asyncio.wait_for(watch, 1)

    asyncio.run(run())
    assert codes == [1]
