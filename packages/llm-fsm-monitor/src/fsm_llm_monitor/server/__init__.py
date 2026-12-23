"""FastAPI web server for fsm_llm_monitor: the dashboard page and the REST and
WebSocket APIs.

The route modules register on ``app`` when they are imported, and FastAPI matches
routes in registration order, so do not reorder the imports below
(``# isort: off`` keeps a formatter from sorting them).
"""

from __future__ import annotations

from .application import (
    STATIC_DIR,
    TEMPLATE_DIR,
    app,
    configure,
    get_manager,
)

# isort: off
from . import routes_monitoring  # noqa: F401
from . import routes_fsm  # noqa: F401
from . import routes_agent  # noqa: F401
from . import routes_visualize  # noqa: F401
from . import routes_builder  # noqa: F401
from . import routes_knowledge  # noqa: F401
from . import websocket  # noqa: F401

# isort: on

__all__ = [
    "STATIC_DIR",
    "TEMPLATE_DIR",
    "app",
    "configure",
    "get_manager",
]
