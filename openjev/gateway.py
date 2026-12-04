"""OPENJEV_BACKEND=gateway: no model, only routing. It holds the one address in front of the model
containers docker-compose.yml runs, whichever of them are switched on, and learns what each one
serves from its own /v1/models, so nothing is wired by hand.

OPENJEV_GATEWAY_BACKENDS lists every model container the gateway may find (compose lists all of
its model services; one that isn't running doesn't resolve and is skipped). Every
OPENJEV_GATEWAY_REFRESH seconds each one's /health is asked, and a healthy one's /v1/models. A
request is passed to the container that serves its model; old names (openjev-1.0, openjev-0.1)
reach their model, and openjev-latest, jev-latest and jev-preview reach the default model
(OPENJEV_DEFAULT_MODEL, else pplx-decider-v1.3, else diffusiongemma-26b, else the first found).
OPENJEV_MODEL_ROUTES adds fixed routes, for a container outside compose.
"""
import asyncio
import logging

import httpx

from .config import GEN_MODEL, OLD_NAMES, SDK_ALIASES

# uvicorn's logger, so that what it finds shows in the container log
log = logging.getLogger("uvicorn.error")

LATEST = "openjev-latest"
DEFAULT_ALIASES = {LATEST} | SDK_ALIASES
# openjev-latest's model when OPENJEV_DEFAULT_MODEL doesn't name one that is running
PREFERRED = ("pplx-decider-v1.3", GEN_MODEL)
HEALTH_TIMEOUT = 2.0


class Directory:
    """What each model container serves, kept fresh by run()."""

    def __init__(self, settings, client):
        self.settings = settings
        self.client = client  # a callable returning the shared httpx client (tests swap it)
        self.found = {url: {"up": False, "models": []} for url in settings.gateway_backends}

    def auth_headers(self):
        h = {}
        if self.settings.api_key:
            h["authorization"] = f"Bearer {self.settings.api_key}"
        if self.settings.origin_secret:
            h["x-origin-secret"] = self.settings.origin_secret
        return h

    async def check(self, url):
        client = self.client()
        try:
            r = await client.get(url + "/health", timeout=HEALTH_TIMEOUT)
            up = r.status_code == 200
            if up:
                m = await client.get(url + "/v1/models", headers=self.auth_headers(), timeout=HEALTH_TIMEOUT)
                m.raise_for_status()
                models = [e for e in m.json()["models"] if e.get("name") and e["name"] != LATEST]
                if [e["name"] for e in models] != [e["name"] for e in self.found[url]["models"]]:
                    log.info("%s serves %s", url, ", ".join(e["name"] for e in models) or "nothing")
                self.found[url]["models"] = models
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            up = False
        if up != self.found[url]["up"]:
            log.info("%s is %s", url, "up" if up else "down")
        self.found[url]["up"] = up

    async def refresh(self):
        await asyncio.gather(*(self.check(url) for url in self.found))

    async def run(self):
        while True:
            await self.refresh()
            await asyncio.sleep(self.settings.gateway_refresh)

    def routes(self):
        """{model name: container url}. A container that went down keeps its models, so their
        requests get a 503 to retry rather than an unknown model."""
        routes = {}
        for url, f in self.found.items():
            for e in f["models"]:
                routes.setdefault(e["name"], url)
        for name, url in self.settings.model_routes.items():
            routes.setdefault(OLD_NAMES.get(name, name), url)
        return routes

    def default(self, routes=None):
        routes = self.routes() if routes is None else routes
        up = [e["name"] for f in self.found.values() if f["up"] for e in f["models"]]
        for name in (self.settings.default_model, *PREFERRED):
            if name and name in routes:
                return name
        return (up or list(routes) or [None])[0]

    def resolve(self, model):
        """(container url, the model's own name), or None for a model no container serves."""
        routes = self.routes()
        name = self.default(routes) if model in DEFAULT_ALIASES else OLD_NAMES.get(model, model)
        return (routes[name], name) if name in routes else None

    def listing(self, known):
        """/v1/models: openjev-latest, then each model a running container serves."""
        out, seen = [], set()
        for f in self.found.values():
            if f["up"]:
                for e in f["models"]:
                    if e["name"] not in seen:
                        seen.add(e["name"])
                        out.append(e)
        for name in self.settings.model_routes:
            name = OLD_NAMES.get(name, name)
            if name not in seen:
                seen.add(name)
                out.append(known.get(name, {"name": name, "description": "", "release_date": ""}))
        default = self.default()
        if default and default in seen:
            entry = next(e for e in out if e["name"] == default)
            out.insert(0, {"name": LATEST, "description": f"This server's default model. Currently {default}.",
                           "release_date": entry.get("release_date", "")})
        return out
