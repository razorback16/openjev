"""Hosting: docker-compose.yml's one service per model behind the gateway (openjev.gateway), and the
settings each model container takes from its GPU (openjev.sizing)."""
import json
from contextlib import contextmanager
import pathlib
import shutil
import subprocess

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from openjev import sizing
from openjev.api import create_app
from openjev.config import Settings

ROOT = pathlib.Path(__file__).resolve().parent.parent
RTX3090 = (24.0, (8, 6))
RTX4090 = (24.0, (8, 9))
PRO6000 = (95.6, (12, 0))

# ---------------------------------------------------------------- sizing


def test_24gb_decider_takes_the_gpu_with_the_int4_checkpoint():
    d = sizing.defaults("decider", *RTX3090)
    assert d["OPENJEV_DECIDER_MODEL"] == "razorback16/pplx-decider-v1.3-W4A16-GPTQ"
    assert d["OPENJEV_GPU_UTIL"] == "0.96" and d["OPENJEV_KV_CACHE_BYTES"] == "800000000"
    assert d["OPENJEV_MAX_NUM_SEQS"] == "8" and d["OPENJEV_DECIDER_MAX_TOKENS"] == "32768"
    assert sizing.defaults("decider", *RTX4090) == d


def test_96gb_shares_are_the_measured_rtx_pro_6000_settings():
    d = sizing.defaults("decider", *PRO6000)
    assert d["OPENJEV_DECIDER_MODEL"] == "/models/pplx-decider-v1.3-FP8"
    assert d["OPENJEV_GPU_UTIL"] == "0.50" and d["OPENJEV_MAX_NUM_SEQS"] == "16"
    assert "OPENJEV_KV_CACHE_BYTES" not in d
    g = sizing.defaults("vllm", *PRO6000)
    assert g == {"OPENJEV_MAX_MODEL_LEN": "65536", "OPENJEV_MAX_NUM_SEQS": "32", "OPENJEV_GPU_UTIL": "0.35"}
    # both, with room for d1 beside them
    assert float(d["OPENJEV_GPU_UTIL"]) + float(g["OPENJEV_GPU_UTIL"]) + 9.5 / PRO6000[0] < 0.95


def test_24gb_diffusiongemma_and_its_kv_cache_on_ampere():
    g = sizing.defaults("vllm", *RTX3090)
    assert g == {"OPENJEV_MAX_MODEL_LEN": "32768", "OPENJEV_MAX_NUM_SEQS": "32", "OPENJEV_GPU_UTIL": "0.93",
                 "OPENJEV_PROMPT_LOGPROB_CHUNK": "256", "OPENJEV_KV_CACHE_DTYPE": "bfloat16"}
    assert "OPENJEV_KV_CACHE_DTYPE" not in sizing.defaults("vllm", *RTX4090)  # native FP8 from Ada up


def test_d1_splits_over_several_gpus():
    assert sizing.defaults("d1", *RTX3090) == {}
    assert sizing.defaults("d1", *RTX3090, n_gpus=2) == {"OPENJEV_DEVICE": "cuda:0,cuda:1"}
    assert sizing.defaults("d1-3b", *RTX3090, n_gpus=2) == {}


def test_tensor_parallel_keeps_its_own_settings():
    env = {"OPENJEV_VLLM_ARGS": "--tensor-parallel-size 2"}
    assert sizing.tensor_parallel("vllm", env) == 2
    assert sizing.tensor_parallel("decider", {"OPENJEV_TENSOR_PARALLEL": "2"}) == 2
    assert sizing.defaults("vllm", *RTX3090, n_gpus=2, tp=2) == {"OPENJEV_KV_CACHE_DTYPE": "bfloat16"}
    assert sizing.defaults("decider", *RTX3090, n_gpus=2, tp=2) == {}
    assert sizing.misfit("vllm", env, "RTX 3090", 23.5, 24.0) is None  # vLLM's own 0.9


def test_misfit_names_the_model_the_gpu_and_what_to_change():
    env = {**sizing.defaults("vllm", *RTX3090), "CUDA_VISIBLE_DEVICES": "0"}
    assert sizing.misfit("vllm", env, "NVIDIA GeForce RTX 3090", 23.5, 24.0) is None
    msg = sizing.misfit("vllm", env, "NVIDIA GeForce RTX 3090", 1.1, 24.0)
    assert "diffusiongemma-26b needs 22.3 GiB" in msg and "GPU 0" in msg and "1.1 of its 24.0 GiB" in msg
    assert "DIFFUSIONGEMMA_GPU" in msg and "OPENJEV_GPU_UTIL" in msg
    # d1 beside the two top models on an RTX PRO 6000: 95.6 x (1 - 0.5 - 0.35) is free
    assert sizing.misfit("d1-3b", {}, "RTX PRO 6000", 95.6 * 0.15, 95.6) is None
    assert "D1_GPU" in sizing.misfit("d1", {}, "RTX 3090", 1.0, 24.0)


def test_main_fills_only_what_is_unset(monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (int(23.6 * 2**30), int(24 * 2**30)))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (8, 6))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "NVIDIA GeForce RTX 3090")
    assert sizing.main({"OPENJEV_BACKEND": "decider", "OPENJEV_MAX_NUM_SEQS": "4"}) == 0
    out = capsys.readouterr().out
    assert "export OPENJEV_DECIDER_MODEL=razorback16/pplx-decider-v1.3-W4A16-GPTQ" in out
    assert "OPENJEV_MAX_NUM_SEQS" not in out  # set already, so kept
    # a second model on the same GPU
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (int(0.9 * 2**30), int(24 * 2**30)))
    assert sizing.main({"OPENJEV_BACKEND": "diffusiongemma"}) == 1
    assert "export" not in capsys.readouterr().out
    assert sizing.main({"OPENJEV_BACKEND": "diffusiongemma", "OPENJEV_SIZING": "0"}) == 0
    assert sizing.main({"OPENJEV_BACKEND": "laya"}) == 0


@pytest.mark.parametrize("backend", ["gateway", "decider"])
def test_entrypoint_runs_sizing_for_models_only(backend, tmp_path):
    # a stand-in python that logs its arguments: sizing prints an export, the server exits
    log = tmp_path / "log"
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\necho \"$@\" >> {log}\n"
                    "[ \"$2\" = openjev.sizing ] && echo 'export OPENJEV_GPU_UTIL=0.5'\nexit 0\n")
    fake.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "OPENJEV_BACKEND": backend}
    r = subprocess.run([shutil.which("bash"), str(ROOT / "docker" / "entrypoint.sh")], env=env,
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    calls = log.read_text().splitlines()
    assert calls == (["-m openjev"] if backend == "gateway" else ["-m openjev.sizing", "-m openjev"])


def test_entrypoint_stops_when_the_model_does_not_fit(tmp_path):
    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\n[ \"$2\" = openjev.sizing ] && { echo 'does not fit' >&2; exit 1; }\nexit 0\n")
    fake.chmod(0o755)
    r = subprocess.run([shutil.which("bash"), str(ROOT / "docker" / "entrypoint.sh")],
                       env={"PATH": f"{tmp_path}:/usr/bin:/bin", "OPENJEV_BACKEND": "decider"},
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 1 and "does not fit" in r.stderr

# ---------------------------------------------------------------- compose


def compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]


def test_every_model_service_is_a_profile_with_its_own_gpu():
    services = compose()
    assert "profiles" not in services["gateway"] and "deploy" not in services["gateway"]
    for name, s in services.items():
        if name == "gateway":
            continue
        assert s["profiles"] == [name]
        assert s["environment"]["CUDA_VISIBLE_DEVICES"] == f"${{{name.upper()}_GPU:-0}}"
        assert all(d.get("required") is False for d in s.get("depends_on", {}).values())
        assert "ports" not in s  # only the gateway is published


def test_the_gateway_knows_every_model_service():
    services = compose()
    backends = services["gateway"]["environment"]["OPENJEV_GATEWAY_BACKENDS"].split(",")
    assert backends == [f"http://{n}:8080" for n in services if n != "gateway"]

# ---------------------------------------------------------------- gateway

DECIDER = {"name": "pplx-decider-v1.3", "description": "Perplexity", "release_date": "2026-11-30"}
DG = {"name": "diffusiongemma-26b", "description": "DiffusionGemma", "release_date": "2026-09-18"}
D1 = {"name": "d1-2b", "description": "Liquid AI", "release_date": "2026-11-30"}
LATEST = {"name": "openjev-latest", "description": "default", "release_date": ""}
BODY = {"state": "s", "model": "openjev-latest", "questions": {"q": {"type": "noul", "instructions": "?"}}}


def backends(up, seen):
    """A MockTransport handler for containers named decider, diffusiongemma and d1; ``up`` is
    which of them answer, and every request lands in ``seen``."""
    lists = {"decider": [LATEST, DECIDER], "diffusiongemma": [LATEST, DG], "d1": [D1]}

    def handler(req):
        seen.append(req)
        host = req.url.host
        if host not in up:
            raise httpx.ConnectError("no such host")
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"models": lists[host]})
        if req.url.path == "/v1/chat/completions":
            return httpx.Response(200, content=b"data: [DONE]\n\n", headers={"content-type": "text/event-stream"})
        body = json.loads(req.content)
        answers = {}
        for k, q in body["questions"].items():
            labels = list(q.get("criteria") or {"true": 0, "false": 0})
            answers[k] = {"type": q["type"], "choice": labels[0], "confidence": 0.5,
                          "probabilities": {lab: 1 / len(labels) for lab in labels}}
        return httpx.Response(200, json={"model": body["model"], "answers": answers,
                                         "usage": {"input_tokens": 1, "output_tokens": 0}})
    return handler


async def stop(task):
    task.cancel()
    try:
        await task
    except BaseException:
        pass


@contextmanager
def gateway(monkeypatch, up, seen, **env):
    monkeypatch.setenv("OPENJEV_GATEWAY_BACKENDS", "http://decider:8080,http://diffusiongemma:8080,http://d1:8080")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with TestClient(create_app(Settings(backend="gateway", origin_secret="s"))) as c:
        c.portal.call(stop, c.app.state.directory_task)  # the test refreshes it itself
        c.app.state.routes = httpx.AsyncClient(transport=httpx.MockTransport(backends(up, seen)))
        c.portal.call(c.app.state.directory.refresh)
        yield c


H = {"x-origin-secret": "s"}


def test_gateway_lists_and_routes_the_models_that_are_up(monkeypatch):
    seen = []
    with gateway(monkeypatch, {"decider", "diffusiongemma"}, seen) as c:
        names = [m["name"] for m in c.get("/v1/models", headers=H).json()["models"]]
        assert names == ["openjev-latest", "pplx-decider-v1.3", "diffusiongemma-26b"]
        assert "pplx-decider-v1.3" in c.get("/v1/models", headers=H).json()["models"][0]["description"]
        # it asks each container's /v1/models with the origin secret
        assert all(r.headers.get("x-origin-secret") == "s" for r in seen if r.url.path == "/v1/models")
        seen.clear()
        for model, host, sent in [("openjev-latest", "decider", "pplx-decider-v1.3"),
                                  ("jev-latest", "decider", "pplx-decider-v1.3"),
                                  ("openjev-1.0", "decider", "pplx-decider-v1.3"),
                                  ("diffusiongemma-26b", "diffusiongemma", "diffusiongemma-26b"),
                                  ("openjev-0.1", "diffusiongemma", "diffusiongemma-26b")]:
            r = c.post("/v1/systemone", json=dict(BODY, model=model), headers=H)
            assert r.status_code == 200 and r.json()["model"] == sent
            assert seen[-1].url.host == host and seen[-1].headers["x-origin-secret"] == "s"
        # the Decisions API, through the same routes
        r = c.post("/v1/decisions", headers=H, json={
            "model": "openjev-latest", "input": "s",
            "questions": [{"type": "choice", "name": "q", "instructions": "?",
                           "choices": [{"value": "a", "description": "A"}, {"value": "b", "description": "B"}]}]})
        assert r.status_code == 200 and r.json()["answers"][0]["choice"] == "a"
        assert seen[-1].url.host == "decider" and seen[-1].url.path == "/v1/systemone"
        assert json.loads(seen[-1].content)["model"] == "pplx-decider-v1.3"
        # chat goes to DiffusionGemma's container
        r = c.post("/v1/chat/completions", headers=H, json={"model": "diffusiongemma-26b", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200 and seen[-1].url.host == "diffusiongemma"
        assert c.post("/v1/chat/completions", headers=H, json={"model": "pplx-decider-v1.3"}).status_code == 404
        # a model nobody serves, in Jev's shape, naming what does run
        r = c.post("/v1/systemone", json=dict(BODY, model="d1-2b"), headers=H)
        assert r.status_code == 400 and "pplx-decider-v1.3, diffusiongemma-26b" in r.json()["detail"]["message"]
        # health: its own, and with ?routes=1 each model's
        assert c.get("/health").json() == {"status": "ok"}
        routes = c.get("/health?routes=1").json()["routes"]
        assert {m: v["status"] for m, v in routes.items()} == {"pplx-decider-v1.3": "ok", "diffusiongemma-26b": "ok"}


def test_gateway_without_the_decider_defaults_to_what_runs(monkeypatch):
    seen = []
    with gateway(monkeypatch, {"d1"}, seen) as c:
        assert [m["name"] for m in c.get("/v1/models", headers=H).json()["models"]] == ["openjev-latest", "d1-2b"]
        r = c.post("/v1/systemone", json=BODY, headers=H)
        assert r.json()["model"] == "d1-2b" and seen[-1].url.host == "d1"  # sent under its own name
        assert c.post("/v1/chat/completions", headers=H, json={"model": "diffusiongemma-26b"}).status_code == 404


def test_gateway_default_model_setting(monkeypatch):
    seen = []
    with gateway(monkeypatch, {"decider", "diffusiongemma"}, seen, OPENJEV_DEFAULT_MODEL="diffusiongemma-26b") as c:
        assert c.post("/v1/systemone", json=BODY, headers=H).json()["model"] == "diffusiongemma-26b"


def test_gateway_keeps_routing_a_model_whose_container_went_down(monkeypatch):
    seen = []
    with gateway(monkeypatch, {"decider", "diffusiongemma"}, seen) as c:
        c.app.state.routes = httpx.AsyncClient(transport=httpx.MockTransport(backends({"decider"}, seen)))
        c.portal.call(c.app.state.directory.refresh)
        names = [m["name"] for m in c.get("/v1/models", headers=H).json()["models"]]
        assert names == ["openjev-latest", "pplx-decider-v1.3"]
        r = c.post("/v1/systemone", json=dict(BODY, model="diffusiongemma-26b"), headers=H)
        assert r.status_code == 503 and r.headers["retry-after"]  # retry, not an unknown model


def test_gateway_with_nothing_up_yet(monkeypatch):
    with gateway(monkeypatch, set(), []) as c:
        assert c.get("/v1/models", headers=H).json() == {"models": []}
        r = c.post("/v1/systemone", json=BODY, headers=H)
        assert r.status_code == 400 and "may still be starting" in r.json()["detail"]["message"]
