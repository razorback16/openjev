"""Priority order (openjev.priority): the gates, shedding at the bound, the priority field on its
way to vLLM, and cancelling on a client's disconnect. vLLM is stubbed."""
import asyncio
import json

import httpx
import pytest
from transformers import AutoTokenizer

from openjev.api import create_app
from openjev.chat import Generator
from openjev.config import Settings
from openjev.engine import Engine, Overloaded
from openjev.priority import Admission, CancelOnDisconnect, PriorityGate, parse_priority, request_priority

TOKENIZER = "nvidia/diffusiongemma-26B-A4B-it-NVFP4"
STATE = {"state": "My card was charged twice.", "model": "jev-latest",
         "questions": {"q": {"type": "noul", "instructions": "billing"}}}


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(TOKENIZER)


def run(coro):
    return asyncio.run(coro)


def test_gate_lets_waiters_through_lowest_priority_first():
    async def main():
        gate = PriorityGate(1)
        await gate.acquire(0)  # the slot is taken
        order = []

        async def wait(name, priority):
            await gate.acquire(priority)
            order.append(name)
            gate.release()

        tasks = [asyncio.create_task(wait(n, p)) for n, p in [("heavy", 900), ("new", 0), ("mid", 50), ("new2", 0)]]
        await asyncio.sleep(0)
        gate.release()
        await asyncio.gather(*tasks)
        return order

    # lowest first; equal priorities in arrival order
    assert run(main()) == ["new", "new2", "mid", "heavy"]


def test_gate_reads_the_request_priority_when_none_is_given():
    async def main():
        gate = PriorityGate(1)
        await gate.acquire()
        order = []

        async def wait(name, priority):
            request_priority.set(priority)
            async with gate:
                order.append(name)

        tasks = [asyncio.create_task(wait("b", 5)), asyncio.create_task(wait("a", 1))]
        await asyncio.sleep(0)
        gate.release()
        await asyncio.gather(*tasks)
        return order

    assert run(main()) == ["a", "b"]


def test_a_cancelled_waiter_neither_keeps_nor_loses_a_slot():
    async def main():
        gate = PriorityGate(1)
        await gate.acquire(0)
        # granted the slot, then cancelled before it resumes: the slot goes back
        granted = asyncio.create_task(gate.acquire(1))
        await asyncio.sleep(0)
        gate.release()
        granted.cancel()
        with pytest.raises(asyncio.CancelledError):
            await granted
        after_granted = gate.free
        # cancelled while still waiting: a later release isn't handed to it
        await gate.acquire(0)
        waiting = asyncio.create_task(gate.acquire(2))
        await asyncio.sleep(0)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        gate.release()
        return after_granted, gate.free, gate.waiting

    assert run(main()) == (1, 1, 0)


def test_priority_field_values():
    assert parse_priority(None) == 0
    assert parse_priority(7) == 7
    assert parse_priority(3.0) == 3
    for bad in ("1", True, 1.5, 2 ** 63):
        with pytest.raises(ValueError):
            parse_priority(bad)


def test_at_the_bound_a_lighter_newcomer_sheds_the_heaviest():
    async def main():
        adm = Admission(2, Overloaded)
        started = asyncio.Event()
        results = {}

        async def request(name, priority):
            task = adm.enter(priority, "full")
            try:
                started.set()
                await asyncio.sleep(10)
                results[name] = "done"
            except asyncio.CancelledError:
                results[name] = "shed" if adm.was_shed(asyncio.current_task()) else "cancelled"
            finally:
                adm.leave(task)

        a = asyncio.create_task(request("light", 1))
        b = asyncio.create_task(request("heavy", 500))
        await asyncio.sleep(0)
        newcomer = asyncio.create_task(request("new", 0))
        await asyncio.sleep(0)
        await b
        refused = None
        try:
            # a heavier newcomer than everything in progress is the one refused
            adm.enter(10_000, "full")
        except Overloaded as e:
            refused = str(e)
        for t in (a, newcomer):
            t.cancel()
        await asyncio.gather(a, newcomer, return_exceptions=True)
        return results, refused, adm.stats

    results, refused, stats = run(main())
    assert results["heavy"] == "shed"
    assert refused == "full"
    assert stats == {"shed": 1, "refused": 1}


def test_equal_priorities_shed_the_newest():
    async def main():
        adm = Admission(2, Overloaded)
        tasks = {}

        async def request(name, priority):
            adm.enter(priority, "full")
            await asyncio.sleep(10)

        for name in ("old", "young"):
            tasks[name] = asyncio.create_task(request(name, 9))
            await asyncio.sleep(0)
        adm.enter(1, "full")  # this test's own task, lighter than both
        await asyncio.sleep(0)
        out = {n: t.cancelled() for n, t in tasks.items()}
        for t in tasks.values():
            t.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        return out

    assert run(main()) == {"old": False, "young": True}


def capture_engine(tok, settings):
    """An Engine whose vLLM is a stub recording each request body."""
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    eng = Engine(settings, tok)
    eng.client = httpx.AsyncClient(base_url="http://vllm", transport=httpx.MockTransport(handler))
    return eng, bodies


def test_reads_send_the_priority_to_vllm(tok):
    async def main(policy):
        eng, bodies = capture_engine(tok, Settings(scheduling_policy=policy))
        request_priority.set(42)
        await eng._post("/v1/chat/completions", {"model": "dgemma"})
        request_priority.set(0)
        await eng._post("/v1/chat/completions", {"model": "dgemma"})
        await eng.client.aclose()
        return bodies

    assert run(main("priority")) == [{"model": "dgemma", "priority": 42}, {"model": "dgemma"}]
    # vLLM refuses a priority other than 0 under first come first served
    assert run(main("fcfs")) == [{"model": "dgemma"}, {"model": "dgemma"}]


def test_chat_sends_the_priority_to_vllm():
    async def main(policy):
        gen = Generator(Settings(scheduling_policy=policy))
        request_priority.set(7)
        upstream, _ = gen.normalize({"model": "diffusiongemma-26b", "priority": 7,
                                     "messages": [{"role": "user", "content": "hi"}]})
        await gen.close()
        return upstream.get("priority")

    assert run(main("priority")) == 7
    assert run(main("fcfs")) is None


def test_scheduling_policy_is_checked():
    with pytest.raises(ValueError):
        Settings(scheduling_policy="lifo")


def test_systemone_answers_529_to_the_heaviest_at_the_bound(tok, monkeypatch):
    """Two reads fill the bound; a lighter third takes the heavier one's place."""
    release = None

    async def slow_read(self, template, slots, sys_text, content, seed, steps=1, prefix=None):
        await release.wait()
        return [{"probs": [0.7, 0.3], "entropy": 0.05} for _ in slots], 10

    monkeypatch.setattr(Engine, "one_read", slow_read)
    app = create_app(Settings(max_queue=2), tokenizer=tok)

    async def main():
        nonlocal release
        release = asyncio.Event()
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                post = lambda p: c.post("/v1/systemone", json={**STATE, "priority": p})
                light = asyncio.create_task(post(5))
                heavy = asyncio.create_task(post(900))
                await asyncio.sleep(0.2)
                newcomer = asyncio.create_task(post(1))
                heavier = await post(10_000)  # heavier than everything: refused at once
                await asyncio.sleep(0.2)
                release.set()
                return [r.status_code for r in await asyncio.gather(light, heavy, newcomer)] + [heavier.status_code]

    assert run(main()) == [200, 529, 200, 529]


def test_bad_priority_is_a_422(tok):
    from fastapi.testclient import TestClient
    with TestClient(create_app(Settings(), tokenizer=tok)) as c:
        r = c.post("/v1/systemone", json={**STATE, "priority": "high"})
    assert r.status_code == 422


def asgi_harness(app_fn, disconnect_after, body=b"{}"):
    """Run CancelOnDisconnect around ``app_fn`` with a client that sends ``body`` and then
    disconnects after ``disconnect_after`` seconds. Returns (what the app saw, on_cancel calls)."""
    seen, cancels = {}, []

    async def main():
        messages = asyncio.Queue()
        await messages.put({"type": "http.request", "body": body, "more_body": False})

        async def receive():
            return await messages.get()

        sent = []

        async def send(message):
            sent.append(message)

        async def disconnect():
            await asyncio.sleep(disconnect_after)
            # a real server answers every later receive with a disconnect
            for _ in range(4):
                await messages.put({"type": "http.disconnect"})

        mw = CancelOnDisconnect(lambda scope, r, s: app_fn(scope, r, s, seen), on_cancel=lambda: cancels.append(1))
        dropper = asyncio.create_task(disconnect())
        await mw({"type": "http", "method": "POST", "path": "/v1/systemone"}, receive, send)
        dropper.cancel()
        seen["sent"] = [m["type"] for m in sent]

    asyncio.run(main())
    return seen, cancels


def test_a_disconnect_before_the_answer_cancels_the_request():
    async def app(scope, receive, send, seen):
        seen["body"] = (await receive())["body"]
        try:
            await asyncio.sleep(10)  # the read
            seen["finished"] = True
        except asyncio.CancelledError:
            seen["cancelled"] = True
            raise

    seen, cancels = asgi_harness(app, disconnect_after=0.05)
    assert seen["body"] == b"{}" and seen.get("cancelled") and "finished" not in seen
    assert cancels == [1] and seen["sent"] == []


def test_a_disconnect_after_the_answer_started_is_left_to_the_stream():
    async def app(scope, receive, send, seen):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await asyncio.sleep(0.15)  # a stream's cleanup must still run
        seen["cleanup"] = True
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    seen, cancels = asgi_harness(app, disconnect_after=0.05)
    assert seen.get("cleanup") and cancels == []


def test_no_base_http_middleware(tok):
    """Starlette's BaseHTTPMiddleware (@app.middleware("http")) runs the route in a task group of
    its own; a disconnect's cancel arriving through it left the connection to vLLM open."""
    from starlette.middleware.base import BaseHTTPMiddleware
    app = create_app(Settings(), tokenizer=tok)
    assert all(m.cls is not BaseHTTPMiddleware for m in app.user_middleware)
    # the disconnect watcher is outermost, so it sees the body being read
    assert app.user_middleware[0].cls is CancelOnDisconnect
