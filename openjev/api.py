"""Jev-compatible HTTP API: POST /v1/systemone and GET /v1/models.
POST /v1/decisions (openjev.decisions) answers OpenAI's Decisions API with the same read.

Request, response and error shapes follow TypeSafe's published OpenAPI 0.2.0,
so their SDKs work against this server by pointing TYPESAFE_BASE_URL at it.
Optional request fields beyond that contract (images, steps, samples, think,
sequential) are ignored by the SDKs and change nothing when left out.
POST /v1/chat/completions (openjev.chat) serves ordinary text generation.

OPENJEV_BACKEND picks what answers: DiffusionGemma through vLLM or MLX, or one
of the small encoder models (openjev.encoders). A request for a model listed in
OPENJEV_MODEL_ROUTES is passed through to the OpenJev container serving it.
OPENJEV_BACKEND=gateway serves no model and passes every request on, to the
container it found serving that model (openjev.gateway).
"""
import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, Union

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from . import __version__
from starlette.background import BackgroundTask

from .chat import MODEL_NAMES as CHAT_MODELS, Generator, MlxGenerator, add_chat_routes, oai_error
from .config import ENCODER_MODELS, GEN_MODEL, MODELS, OLD_NAMES, Settings, served_models
from .decisions import DecisionRequest, oai_error_body, param_of, to_decision, to_systemone
from .engine import Engine, Overloaded, SchemaError, Upstream, model_ns
from .priority import CancelOnDisconnect, QueueLog, request_priority

JSONContent = Union[str, dict[str, Any], list[Any]]
Described = Union[str, dict[str, Any], list[Any], None]


class NoulCriteria(BaseModel):
    true: Described = None
    false: Described = None


class NoulQuestion(BaseModel):
    type: Literal["noul"]
    instructions: Described = None
    criteria: NoulCriteria | None = None


class ChoiceQuestion(BaseModel):
    type: Literal["choice"]
    instructions: Described = None
    criteria: dict[str, Described]


class ScoreQuestion(BaseModel):
    type: Literal["score"]
    instructions: Described = None
    # one level is a valid score with one possible answer, as on Jev
    criteria: list[JSONContent] = Field(min_length=1)


Question = Annotated[Union[NoulQuestion, ChoiceQuestion, ScoreQuestion], Field(discriminator="type")]


class ImageObject(BaseModel):
    content_type: str
    base64: str


class SystemOneRequest(BaseModel):
    state: JSONContent
    model: str
    questions: dict[str, Question] = Field(min_length=1)
    images: list[Union[str, ImageObject]] | None = None
    steps: int | None = Field(default=None, ge=1, le=8)
    samples: int | None = Field(default=None, ge=1, le=32)
    think: int | None = Field(default=None, ge=0, le=4096)
    sequential: bool | None = None
    # lower is served sooner (openjev.priority); a front proxy such as Codiv sets it
    priority: int | None = Field(default=None, ge=-(2 ** 63), le=2 ** 63 - 1)


IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}


def image_parts(images, settings):
    """Validate the request's images and turn them into OpenAI-style parts."""
    if len(images) > settings.max_images:
        raise SchemaError(f"at most {settings.max_images} images per request", ("body", "images"))
    parts = []
    for i, im in enumerate(images):
        loc = ("body", "images", i)
        if isinstance(im, str):
            head, sep, data = im.partition(",")
            ctype = head.removeprefix("data:").removesuffix(";base64")
            if not (sep and head.startswith("data:") and head.endswith(";base64")):
                raise SchemaError("an image is a data:image/...;base64 string or a {content_type, base64} object", loc)
        else:
            ctype, data = im.content_type, im.base64
        if ctype not in IMAGE_TYPES:
            raise SchemaError(f"image type {ctype!r} is not supported; use JPEG, PNG, WebP or GIF", loc)
        # The decoded size is 3 bytes per 4 base64 characters, minus padding. Reject
        # on that bound first: a body can carry far more base64 than the limit, and
        # decoding it to find out costs exactly the memory the limit exists to save.
        if 3 * (len(data) // 4) - 2 > settings.max_image_bytes:
            raise SchemaError(f"image data is larger than the {settings.max_image_bytes} byte limit", loc)
        try:
            size = len(base64.b64decode(data, validate=True))
        except (binascii.Error, ValueError):
            raise SchemaError("image data is not valid base64", loc) from None
        if size > settings.max_image_bytes:
            raise SchemaError(f"image is {size} bytes; the limit is {settings.max_image_bytes}", loc)
        parts.append({"type": "image_url", "image_url": {"url": f"data:{ctype};base64,{data}"}})
    return parts


def error(status, error_type, message, headers=None):
    return JSONResponse({"detail": {"error_type": error_type, "message": message}}, status_code=status, headers=headers)


log = logging.getLogger("openjev")
# how often a backend that runs vLLM in this process (Clef, pplx-decider-v1.3) checks that its
# engine is alive
ENGINE_WATCH_SECONDS = 5.0


async def exit_when_engine_dies(engine, interval=ENGINE_WATCH_SECONDS, exit=os._exit):
    """Exits the process once the vLLM engine inside ``engine`` dies. A dead engine (a CUDA out
    of memory, say) leaves the API server up and failing every request, and Docker doesn't
    restart an unhealthy container; exiting lets its restart policy start it again."""
    while not getattr(getattr(engine, "engine", None), "errored", False):
        await asyncio.sleep(interval)
    log.error("openjev: the model's vLLM engine died (its error is above); exiting, so the container restarts")
    logging.shutdown()
    exit(1)

# A rejected body is never logged: only where it was wrong and why, so common client
# mistakes are visible without keeping anyone's data.
def log_invalid(request, parts, status=422):
    log.warning("%s %s %s", status, getattr(request.state, "request_id", "-"), "; ".join(parts) or "invalid request")


TRIM_DEPTH, TRIM_ITEMS, TRIM_CHARS = 4, 20, 500


def trim(value, depth=0):
    """A value safe to echo in an error: deep or long parts become a placeholder."""
    if isinstance(value, str):
        return value if len(value) <= TRIM_CHARS else value[:TRIM_CHARS] + "..."
    if isinstance(value, (dict, list)):
        if depth >= TRIM_DEPTH:
            return "..."
        if isinstance(value, dict):
            out = {str(k): trim(v, depth + 1) for k, v in list(value.items())[:TRIM_ITEMS]}
            if len(value) > TRIM_ITEMS:
                out["..."] = f"{len(value) - TRIM_ITEMS} more"
            return out
        return [trim(v, depth + 1) for v in value[:TRIM_ITEMS]] + (["..."] if len(value) > TRIM_ITEMS else [])
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:TRIM_CHARS]


def semantic_error(loc, msg, request=None):
    """A request whose shape is fine but whose meaning isn't, in Jev's shape: 400 with a
    plain-string detail. Field-level problems stay 422 with a list (see invalid_body)."""
    if request is not None:
        log_invalid(request, [f"{'.'.join(str(p) for p in loc)}: {msg}"], status=400)
    return JSONResponse({"detail": msg}, status_code=400)


def create_app(settings=None, tokenizer=None):
    settings = settings or Settings()
    if settings.backend not in ("vllm", "mlx", "gateway", *ENCODER_MODELS):
        raise ValueError(f"unknown backend {settings.backend!r}; use one of vllm, mlx, gateway, {', '.join(ENCODER_MODELS)}")
    mlx = settings.backend == "mlx"
    gateway = settings.backend == "gateway"
    encoder = settings.backend in ENCODER_MODELS
    model_version, model_names, own_models = (None, set(), []) if gateway else served_models(settings.backend)
    known = {m["name"]: m for m in [*MODELS, *ENCODER_MODELS.values()]}
    models_list = own_models + [known.get(name, {"name": name, "description": "", "release_date": ""})
                                for name in settings.model_routes if name not in model_names and name not in OLD_NAMES]

    @asynccontextmanager
    async def lifespan(app):
        app.state.routes = httpx.AsyncClient(timeout=httpx.Timeout(settings.forward_timeout, connect=5.0))
        if gateway:
            from .gateway import Directory
            app.state.directory = Directory(settings, lambda: app.state.routes)
            app.state.directory_task = asyncio.create_task(app.state.directory.run())
            yield
            app.state.directory_task.cancel()
            await app.state.routes.aclose()
            return
        if encoder:
            from .encoders import ENGINES
            app.state.engine = ENGINES[settings.backend](settings)
            watch = None
            if hasattr(app.state.engine, "start"):  # Clef and the decider start vLLM in this process
                await app.state.engine.start()
                watch = asyncio.create_task(exit_when_engine_dies(app.state.engine))
            app.state.queue_log = QueueLog({"reads": app.state.engine.admission})
            queue_task = asyncio.create_task(app.state.queue_log.run())
            yield
            queue_task.cancel()
            if watch:
                watch.cancel()
            await app.state.engine.close()
            await app.state.routes.aclose()
            return
        tok = tokenizer
        if tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(settings.mlx_model if mlx else settings.tokenizer)
        if mlx:
            from .mlx_backend import MlxEngine
        app.state.engine = (MlxEngine if mlx else Engine)(settings, tok)
        app.state.generator = (MlxGenerator(settings, app.state.engine) if mlx
                               else Generator(settings))
        app.state.queue_log = QueueLog({"reads": app.state.engine.admission,
                                        "chat waiting": app.state.generator.waiters})
        queue_task = asyncio.create_task(app.state.queue_log.run())
        yield
        queue_task.cancel()
        await app.state.engine.close()
        await app.state.generator.close()
        await app.state.routes.aclose()

    app = FastAPI(title="OpenJev", version=__version__, lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_body(request: Request, exc: RequestValidationError):
        """Jev's 422 shape, with the reason logged. The offending value is trimmed: a
        deeply nested body used to exhaust the stack while the error was encoded."""
        if any(e.get("type") == "union_tag_invalid" for e in exc.errors()):
            # an unknown question type, which Jev answers generically
            log_invalid(request, [f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('type')}" for e in exc.errors()])
            return error(400, "api_usage_error", "Invalid request.")
        errors = []
        for e in exc.errors():
            out = {"type": e.get("type"), "loc": list(e.get("loc", ())), "msg": e.get("msg"), "input": trim(e.get("input"))}
            for extra in ("ctx", "url"):  # keep what FastAPI's own handler sends
                if extra in e:
                    out[extra] = trim(e[extra])
            errors.append(out)
        log_invalid(request, [f"{'.'.join(str(p) for p in e['loc'])}: {e['type']}" for e in errors])
        rid = getattr(request.state, "request_id", None)
        return JSONResponse({"detail": errors}, status_code=422,
                            headers={"x-typesafe-request-id": rid, "x-request-id": rid} if rid else None)

    # plain ASGI, not @app.middleware("http"): Starlette's BaseHTTPMiddleware runs the route in a
    # task group of its own, and a cancel arriving through it (a client's disconnect) left the
    # connection to vLLM open, so vLLM finished reads nobody would receive
    app.add_middleware(RequestIdAndAuth, settings=settings)

    def disconnected():
        if (queue_log := getattr(app.state, "queue_log", None)) is not None:
            queue_log.disconnected()

    # outermost: a client gone before its answer cancels the work (openjev.priority)
    app.add_middleware(CancelOnDisconnect, on_cancel=disconnected)

    @app.get("/health")
    async def health(request: Request, routes: bool = False):
        """This container's health. With ?routes=1, also each routed container's own /health,
        asked at once with a short timeout: no reads, so a busy GPU doesn't slow it. The status
        code stays this container's own, so its healthcheck never fails for another's sake."""
        # a vLLM engine that died (a CUDA OOM, say) leaves the API server up: report it, so the
        # container's healthcheck fails and it can be restarted
        llm = getattr(getattr(request.app.state, "engine", None), "engine", None)
        dead = getattr(llm, "errored", False)
        body = {"status": "engine_dead" if dead else "ok"}
        table = request.app.state.directory.routes() if gateway else settings.model_routes
        if routes and table:
            body["routes"] = await route_health(request.app.state.routes, table)
        return JSONResponse(body, status_code=503) if dead else body

    @app.get("/v1/models")
    async def models(request: Request):
        if gateway:
            return {"models": request.app.state.directory.listing(known)}
        return {"models": models_list}

    def route(request, model):
        """(url, the name to send) for a model another container serves, else None. The name is
        None when the request is passed on unchanged."""
        if gateway:
            return request.app.state.directory.resolve(model)
        if model in settings.model_routes and model not in model_names:
            return settings.model_routes[model], None
        return None

    async def answer(req: SystemOneRequest, request: Request, body=None):
        """Answer a Jev request: its response body, or an error response in Jev's shapes.
        /v1/systemone sends either as is; /v1/decisions translates both, and passes the
        Jev ``body`` a routed model's container is sent in place of its own."""
        if (to := route(request, req.model)) is not None:
            return await forward(request, to[0], body, model=to[1])
        if gateway:
            names = list(request.app.state.directory.routes())
            return error(400, "api_usage_error", f"Unknown model: {req.model}. This server runs "
                         + (", ".join(names) if names else "no model yet; the models may still be starting") + ".")
        if req.model not in model_names:
            # Jev's shape for a model it doesn't serve
            return error(400, "api_usage_error", f"Unknown model: {req.model}")
        if len(req.questions) > settings.max_questions:
            # a request's questions fan out into canvas-sized groups, each a read of
            # its own; without a cap one body is unbounded work for the model
            return semantic_error(("body", "questions"),
                                  f"at most {settings.max_questions} questions per request", request)
        questions = {k: q.model_dump() for k, q in req.questions.items()}
        options = {"steps": req.steps, "samples": req.samples, "think": req.think, "sequential": req.sequential}
        engine = request.app.state.engine
        request_priority.set(req.priority or 0)
        try:
            images = image_parts(req.images, settings) if req.images else None
            # Same request, same noise draws: answers are reproducible.
            key = [req.state, questions] + ([[p["image_url"]["url"] for p in images]] if images else [])
            seed = int.from_bytes(hashlib.sha256(json.dumps(key, sort_keys=True).encode()).digest()[:4], "big")
            answers, input_tokens, thought_tokens = await engine.decide(questions, req.state, seed, images, options)
        except SchemaError as e:
            return semantic_error(e.loc, str(e), request=request)
        except Upstream as e:
            return semantic_error(["body"], f"the model rejected this request: {e}", request=request)
        except Overloaded as e:
            return error(529, "overloaded_error", str(e), {"retry-after": "1"})
        except httpx.HTTPError as e:
            return error(503, "api_error", f"inference backend unavailable: {type(e).__name__}", {"retry-after": "2"})
        except asyncio.CancelledError:
            # a lighter request took this one's place at the bound (openjev.priority)
            admission = getattr(engine, "admission", None)
            if admission is not None and admission.was_shed(asyncio.current_task()):
                return error(529, "overloaded_error", "OpenJev is at capacity. Retry shortly.", {"retry-after": "1"})
            raise
        # output_tokens stays 0 as in Jev's contract unless a thought was generated
        return {"model": model_version, "answers": answers,
                "usage": {"input_tokens": input_tokens, "output_tokens": thought_tokens}}

    @app.post("/v1/systemone")
    async def systemone(req: SystemOneRequest, request: Request):
        return await answer(req, request)

    @app.post("/v1/decisions")
    async def decisions(request: Request):
        """OpenAI's Decisions API over the same read (openjev.decisions)."""
        try:
            body = json.loads(await request.body())
            req = DecisionRequest.model_validate(body)
            jev_body = to_systemone(req)
            jev = SystemOneRequest.model_validate(jev_body)
        except ValueError as e:  # bad JSON, a ValidationError, or a SchemaError
            if isinstance(e, ValidationError):
                first = e.errors()[0]
                loc, msg = first.get("loc", ()), first.get("msg", "Invalid request.")
            elif isinstance(e, SchemaError):
                loc, msg = e.loc, str(e)
            else:
                loc, msg = (), "The request body is not valid JSON."
            log_invalid(request, [f"{'.'.join(str(p) for p in loc)}: {msg}"], status=400)
            return JSONResponse({"error": {"message": msg, "type": "invalid_request_error",
                                           "param": param_of(loc), "code": None}}, status_code=400)
        result = await answer(jev, request, json.dumps(jev_body).encode())
        if not isinstance(result, Response):
            return to_decision(req, result)
        try:
            payload = json.loads(result.body)
        except ValueError:
            payload = None
        if result.status_code == 200 and isinstance(payload, dict) and "answers" in payload:
            return to_decision(req, payload)  # answered by a routed container
        keep = {h: result.headers[h] for h in ("retry-after",) if h in result.headers}
        return JSONResponse(oai_error_body(result.status_code, payload), status_code=result.status_code, headers=keep)

    if gateway:
        def chat_routes(request):
            # text generation is DiffusionGemma's, under the names its container's chat answers to
            to = request.app.state.directory.resolve(GEN_MODEL)
            return {m: to[0] for m in CHAT_MODELS} if to else {}
        add_chat_forward(app, chat_routes)
    elif not encoder:
        add_chat_routes(app)
    elif static := {m: url for m, url in settings.model_routes.items() if m in CHAT_MODELS}:
        add_chat_forward(app, lambda request: static)

    return app


FORWARD_HEADERS = ("authorization", "x-origin-secret", "content-type")


ROUTE_HEALTH_TIMEOUT = 2.0


async def route_health(client, routes):
    """{model: {"status", "ms"}} for each routed model, from its container's GET /health. Models
    that share a container (diffusiongemma-26b and openjev-0.1) share one request."""
    async def one(url):
        started = time.perf_counter()
        try:
            r = await client.get(url + "/health", timeout=ROUTE_HEALTH_TIMEOUT)
            try:
                status = r.json().get("status")
            except ValueError:
                status = None
            status = status or ("ok" if r.status_code == 200 else f"http_{r.status_code}")
            if r.status_code != 200 and status == "ok":
                status = f"http_{r.status_code}"
        except httpx.TimeoutException:
            status = "timeout"
        except httpx.HTTPError:
            status = "unreachable"
        return {"status": status, "ms": round((time.perf_counter() - started) * 1000)}

    urls = sorted(set(routes.values()))
    results = dict(zip(urls, await asyncio.gather(*(one(u) for u in urls))))
    return {model: results[url] for model, url in routes.items()}


async def forward(request, url, content=None, model=None):
    """Pass a request through to the container serving its model, and its answer back
    unchanged: that container applies the same contract and its own auth. ``content``
    replaces the body, for a request that arrived in another API's words; ``model`` replaces
    its model, for a name only the gateway knows (an alias, an old name)."""
    headers = {h: request.headers[h] for h in FORWARD_HEADERS if h in request.headers}
    if model is not None:
        body = json.loads(content or await request.body())
        if body.get("model") != model:
            content = json.dumps({**body, "model": model}).encode()
    if content is not None:
        headers["content-type"] = "application/json"
    started = time.perf_counter_ns()
    try:
        r = await request.app.state.routes.post(url + "/v1/systemone", content=content or await request.body(),
                                                headers=headers)
    except httpx.HTTPError as e:
        return error(503, "api_error", f"inference backend unavailable: {type(e).__name__}", {"retry-after": "2"})
    finally:
        # the other container's time, network included, is the model's time here
        spent = model_ns.get()
        if spent is not None:
            spent[0] += time.perf_counter_ns() - started
    keep = {h: r.headers[h] for h in ("content-type", "retry-after") if h in r.headers}
    return Response(r.content, status_code=r.status_code, headers=keep)


def add_chat_forward(app, chat_routes):
    """POST /v1/chat/completions for a text model another container serves, as DiffusionGemma
    behind pplx-decider-v1.3 or the gateway: passed through unchanged, a stream streamed as it
    arrives. ``chat_routes(request)`` is {model name: container url}."""
    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.body()
        try:
            model = json.loads(body).get("model")
        except (ValueError, AttributeError):
            return oai_error(400, "The request body is not valid JSON.")
        routes = chat_routes(request)
        if model not in routes:
            return oai_error(404, f"Model {model!r} not found. Available: {', '.join(routes) or 'none'}.",
                             code="model_not_found")
        headers = {h: request.headers[h] for h in FORWARD_HEADERS if h in request.headers}
        client = request.app.state.routes
        try:
            r = await client.send(client.build_request("POST", routes[model] + "/v1/chat/completions",
                                                       content=body, headers=headers), stream=True)
        except httpx.HTTPError as e:
            return oai_error(503, f"inference backend unavailable: {type(e).__name__}", "api_error",
                             headers={"retry-after": "2"})
        keep = {h: r.headers[h] for h in ("content-type", "retry-after") if h in r.headers}
        return StreamingResponse(r.aiter_bytes(), status_code=r.status_code, headers=keep,
                                 background=BackgroundTask(r.aclose))


class RequestIdAndAuth:
    """ASGI middleware: a request id on every response (x-typesafe-request-id, x-request-id), the
    model/server/total split in server-timing, and for /v1/ the auth check and the capped body.
    The body is read here and replayed to the route."""

    def __init__(self, app, settings):
        self.app = app
        self.settings = settings

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = "req_" + secrets.token_hex(16)
        scope.setdefault("state", {})["request_id"] = rid
        ids = [(b"x-typesafe-request-id", rid.encode()), (b"x-request-id", rid.encode())]
        if scope["path"].startswith("/v1/"):
            request = Request(scope)
            denied = check_auth(self.settings, request)
            if denied is None and scope.get("method") == "POST":
                body, denied = await read_capped_body(self.settings, request.headers, receive)
                if denied is None:
                    receive = replay(body, receive)
            if denied is not None:
                denied.headers["x-typesafe-request-id"] = rid
                denied.headers["x-request-id"] = rid
                return await denied(scope, receive, send)
        spent = [0]
        model_ns.set(spent)
        started = time.perf_counter_ns()

        async def timed_send(message):
            if message["type"] == "http.response.start":
                total_ms = (time.perf_counter_ns() - started) / 1e6
                model_ms = spent[0] / 1e6
                timing = (f"model;dur={model_ms:.1f}, server;dur={max(0.0, total_ms - model_ms):.1f}, "
                          f"total;dur={total_ms:.1f}")
                drop = {b"server-timing", b"x-typesafe-request-id", b"x-request-id"}
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() not in drop]
                message = {**message, "headers": headers + [(b"server-timing", timing.encode()), *ids]}
            await send(message)

        await self.app(scope, receive, timed_send)


async def read_capped_body(settings, headers, receive):
    """(body, None) for a POST body up to OPENJEV_MAX_BODY_BYTES, or (None, the 413) past it.
    Neither uvicorn nor FastAPI bounds a body; this runs past auth, so an anonymous giant is
    refused before it costs any memory."""
    too_big = error(413, "api_usage_error", f"request body is larger than {settings.max_body_bytes} bytes")
    try:
        if int(headers.get("content-length", "0")) > settings.max_body_bytes:
            return None, too_big  # declared too big: refused without reading a byte
    except ValueError:
        pass
    body = bytearray()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            break
        body.extend(message.get("body", b""))
        if len(body) > settings.max_body_bytes:
            return None, too_big
        if not message.get("more_body", False):
            break
    return bytes(body), None


def replay(body, receive):
    """A receive that gives the route ``body`` once, then the server's own messages (a disconnect)."""
    sent = False

    async def receive_replayed():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return receive_replayed


def check_auth(settings, request):
    # compare as bytes: compare_digest on str raises TypeError for non-ASCII,
    # and a header is latin-1 decoded, so a non-ASCII credential was a 500
    if settings.origin_secret:
        got = request.headers.get("x-origin-secret", "")
        if not hmac.compare_digest(got.encode(), settings.origin_secret.encode()):
            return error(403, "permission_error", "Direct access to this origin is not allowed.")
    if settings.api_key:
        auth = request.headers.get("authorization", "")
        if not auth:
            return error(403, "authentication_error", "Must supply an API key! Check your request and try again.")
        token = auth.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(token.encode(), settings.api_key.encode()):
            return error(401, "authentication_error", "Cannot authenticate with the server. Please check your API key and try again.")
    return None
