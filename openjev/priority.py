"""Serving requests in priority order: a request's ``priority`` field (lower is sooner, 0 by
default) orders it everywhere it can wait.

- vLLM orders its own waiting line when started with ``--scheduling-policy priority``
  (OPENJEV_SCHEDULING_POLICY). vLLM 0.34 never preempts a running request to admit a waiting
  one: a head of the line that doesn't fit waits for running work to finish.
- OpenJev's own gates in front of vLLM (OPENJEV_MAX_INFLIGHT, OPENJEV_GEN_MAX_INFLIGHT) let
  waiters through in the same order (PriorityGate), so OpenJev never reorders what vLLM would.
- At the bound on requests in progress (OPENJEV_MAX_QUEUE, OPENJEV_GEN_MAX_QUEUE), a request
  lighter than the heaviest one in progress takes that one's place, and the heaviest gets the
  529 (Admission). Heavy users absorb overload, not whoever arrived last.
- A client that disconnects cancels its request (CancelOnDisconnect), and with it the vLLM work.

A front proxy computes priorities (Codiv: each user's recent tokens). Without one, every
request is 0 and the order is first come first served.
"""

import asyncio
import contextvars
import heapq
import itertools
import logging
import time

log = logging.getLogger("openjev")

# the priority of the request being served, for the code that talks to vLLM
request_priority = contextvars.ContextVar("request_priority", default=0)

# vLLM's bounds for a priority (a signed 64-bit integer)
PRIORITY_MIN, PRIORITY_MAX = -(2 ** 63), 2 ** 63 - 1


def parse_priority(value):
    """A request body's ``priority``: an integer within vLLM's bounds, else ValueError. None is 0."""
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        else:
            raise ValueError(f"priority must be an integer, got {value!r}")
    if not PRIORITY_MIN <= value <= PRIORITY_MAX:
        raise ValueError(f"priority must be a signed 64-bit integer, got {value!r}")
    return value


class PriorityGate:
    """A semaphore whose waiters go through in (priority, arrival) order."""

    def __init__(self, slots):
        self.free = slots
        self._heap = []
        self._seq = itertools.count()

    @property
    def waiting(self):
        return sum(1 for _, _, f in self._heap if not f.done())

    async def acquire(self, priority=None):
        if priority is None:
            priority = request_priority.get()
        if self.free > 0 and not self.waiting:
            self.free -= 1
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._heap, (priority, next(self._seq), fut))
        try:
            await fut
        except BaseException:
            if fut.done() and not fut.cancelled():
                # granted the slot, then cancelled before resuming: hand it on
                self.release()
            else:
                fut.cancel()  # skipped by release() from now on
            raise

    def release(self):
        while self._heap:
            _, _, fut = heapq.heappop(self._heap)
            if not fut.done():
                fut.set_result(None)
                return
        self.free += 1

    async def __aenter__(self):
        # the priority of the request being served (request_priority), as asyncio.Semaphore's
        # drop-in replacement
        await self.acquire()

    async def __aexit__(self, *exc):
        self.release()


class Shed(Exception):
    """This request was in progress when a lighter one arrived at the bound: a 529."""


class Admission:
    """At most ``limit`` requests in progress. Past it, the newcomer takes the place of the
    heaviest request in progress (highest priority, newest of a tie) when it is lighter, and that
    request's task is cancelled; otherwise the newcomer is refused. ``enter`` raises Overloaded
    for a refusal; the shed request sees CancelledError, which ``shed`` turns into Shed."""

    def __init__(self, limit=None, overloaded=None):
        self.limit = float("inf") if limit is None else limit
        self.overloaded = overloaded  # the exception class for a refusal
        self.active = {}  # task -> (priority, seq)
        self.shed_tasks = set()
        self._seq = itertools.count()
        self.stats = {"shed": 0, "refused": 0}

    def __len__(self):
        return len(self.active)

    def enter(self, priority, message):
        """Admit the current task, shedding a heavier one or raising Overloaded at the bound."""
        if len(self.active) >= self.limit and not self.shed_heavier(priority):
            self.stats["refused"] += 1
            raise self.overloaded(message)
        return self.track(priority)

    def track(self, priority):
        """Count the current task as in progress, with no bound."""
        task = asyncio.current_task()
        self.active[task] = (priority, next(self._seq))
        return task

    def shed_heavier(self, priority):
        """Cancel the heaviest task in progress (highest priority, newest of a tie) if it is
        heavier than ``priority``; True if one was."""
        if not self.active:
            return False
        victim, (vp, _) = max(self.active.items(), key=lambda kv: kv[1])
        if vp <= priority:
            return False
        del self.active[victim]
        self.shed_tasks.add(victim)
        self.stats["shed"] += 1
        victim.cancel()
        return True

    def leave(self, task):
        self.active.pop(task, None)

    def was_shed(self, task):
        """True once for a task this admission cancelled to make room; it is uncancelled, so the
        request can answer its 529."""
        if task in self.shed_tasks:
            self.shed_tasks.discard(task)
            task.uncancel()
            return True
        return False

    def priorities(self):
        values = [p for p, _ in self.active.values()]
        return (min(values), max(values)) if values else (None, None)


class CancelOnDisconnect:
    """ASGI middleware: a client that disconnects before its response has started cancels the
    request, so the GPU stops working for nobody. FastAPI doesn't do this for handlers that
    return a body; a stream already stops on its own once it has started.

    It listens for the disconnect only after the whole body has been read, so it never takes a
    body chunk from the app, and never once the response has started (a stream's cleanup must
    run)."""

    def __init__(self, app, on_cancel=None):
        self.app = app
        self.on_cancel = on_cancel

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        body_read = asyncio.Event()
        started = False

        async def wrapped_receive():
            message = await receive()
            if message["type"] == "http.disconnect" or not message.get("more_body", False):
                body_read.set()
            return message

        async def wrapped_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        app_task = asyncio.ensure_future(self.app(scope, wrapped_receive, wrapped_send))
        disconnected = False

        async def watch():
            nonlocal disconnected
            await body_read.wait()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    if not started and not app_task.done():
                        disconnected = True
                        app_task.cancel()
                    return

        watcher = asyncio.ensure_future(watch())
        try:
            await app_task
        except asyncio.CancelledError:
            if not disconnected:
                raise
            if self.on_cancel:
                self.on_cancel()
        finally:
            watcher.cancel()


class QueueLog:
    """A log line every ``every`` seconds while requests are in progress: how many, their
    priority range, and the sheds, refusals and disconnects since the last line."""

    def __init__(self, admissions, every=60.0):
        self.admissions = admissions  # {name: Admission}
        self.every = every
        self.disconnects = 0
        self._last = time.monotonic()

    def disconnected(self):
        self.disconnects += 1

    def tick(self):
        now = time.monotonic()
        if now - self._last < self.every:
            return
        self._last = now
        parts = []
        for name, a in self.admissions.items():
            lo, hi = a.priorities()
            if len(a) or a.stats["shed"] or a.stats["refused"]:
                parts.append(f"{name}: {len(a)} in progress, priority {lo}..{hi}, "
                             f"{a.stats['shed']} shed, {a.stats['refused']} refused")
            a.stats = {"shed": 0, "refused": 0}
        if parts or self.disconnects:
            log.info("openjev queue: %s; %d cancelled on disconnect", "; ".join(parts) or "idle", self.disconnects)
        self.disconnects = 0

    async def run(self):
        while True:
            await asyncio.sleep(min(self.every, 5.0))
            self.tick()
