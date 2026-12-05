import logging
import os

import uvicorn

from .api import create_app

# OpenJev's own lines (the queue line, refused bodies) at the server's log level; uvicorn sets up
# only its own loggers
level = os.environ.get("OPENJEV_LOG_LEVEL", "info")
log = logging.getLogger("openjev")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
    log.addHandler(handler)
    log.setLevel(level.upper())
    log.propagate = False

uvicorn.run(create_app(), host=os.environ.get("OPENJEV_HOST", "127.0.0.1"), port=int(os.environ.get("OPENJEV_PORT", "8080")),
            log_level=level)
