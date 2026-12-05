"""
CLI entry point for fsm_llm.monitor.

Usage:
    python -m fsm_llm.monitor [--host HOST] [--port PORT] [--api-key KEY] [--otel] [--roles FILE] [--env-file PATH]
    fsm-llm-monitor [--host HOST] [--port PORT] [--api-key KEY] [--otel] [--roles FILE] [--env-file PATH]
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

from fsm_llm.cli_support import add_env_file, apply_env_file, report_error
from fsm_llm.constants import CLI_EXIT_FAILURE, CLI_EXIT_INTERRUPTED, CLI_EXIT_OK
from fsm_llm.core.fsm_library import LibraryError

from .constants import DEFAULT_TRUSTED_HOSTS

_LOOPBACK_HOSTS = frozenset(DEFAULT_TRUSTED_HOSTS)
_WILDCARD_HOSTS = {"0.0.0.0", "::", ""}


def _browser_url(host: str, port: int) -> str:
    """URL a local browser can open for a bind address."""
    if host in _WILDCARD_HOSTS:
        host = "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}"


def _open_when_listening(url: str, host: str, port: int, timeout: float = 15.0) -> None:
    """Open the browser once the port accepts connections (never if the
    server failed to bind)."""
    probe = "127.0.0.1" if host in _WILDCARD_HOSTS else host
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((probe, port), timeout=0.5):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.2)


def main_cli() -> None:
    """Main CLI entry point for fsm_llm.monitor."""
    parser = argparse.ArgumentParser(
        prog="fsm-llm-monitor",
        description="FSM-LLM Monitor — Web-based monitoring dashboard",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show version and exit",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Show monitor info and exit",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind to (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8420,
        help="Port to bind to (default: 8420)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Don't auto-open the browser",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=(
            "Require this key for mutating and sensitive routes "
            "(default: FSM_LLM_MONITOR_API_KEY env var)"
        ),
    )
    parser.add_argument(
        "--otel",
        action="store_true",
        help="Export monitor events as OpenTelemetry spans (console exporter)",
    )
    parser.add_argument(
        "--event-log",
        metavar="DIR",
        default=None,
        help="Show the event logs under DIR on the Event log page (read only)",
    )
    parser.add_argument(
        "--executables",
        metavar="DIR",
        default=None,
        help="Pattern files (*.json) in DIR are launchable agent types beside the "
        "built-in ones (a file named like a built-in is refused)",
    )
    parser.add_argument(
        "--library",
        metavar="DIR",
        default=None,
        help="Serve the library in DIR (fsms/<name>.json and executables/<name>.json, the one "
        "`fsm-llm --library`, `fsm-llm-meta --library` and `fsm-llm-run --library` use): list, "
        "save, check and launch by name; library agents and workflows launch by name; created "
        "on the first save",
    )
    parser.add_argument(
        "--okf",
        metavar="DIR",
        default=None,
        help="Browse and edit the OKF bundles in DIR on the Knowledge page (each subfolder is "
        "one bundle; nothing is created until the first save)",
    )
    parser.add_argument(
        "--skills",
        metavar="DIR",
        default=None,
        help="Browse and edit the Agent Skills folders in DIR on the Knowledge page (each "
        "subfolder holding SKILL.md is one skill; nothing in a skill is ever run)",
    )
    parser.add_argument(
        "--roles",
        metavar="FILE",
        default=None,
        help="Serve the roles of an FSM that name a connection from the role file FILE (JSON: "
        "connection name to model, temperature, max_tokens, api_base and api_key_env, the key "
        "given by the NAME of an environment variable and never inline; tools are stubs and "
        "approvals none). Without it a role that names a connection is refused at launch",
    )
    add_env_file(parser)
    args = parser.parse_args()

    if args.version:
        from .__version__ import __version__

        print(f"fsm_llm.monitor {__version__}")
        sys.exit(CLI_EXIT_OK)

    if args.info:
        from .__version__ import __version__

        print(f"FSM-LLM Monitor v{__version__}")
        print("Web-based monitoring dashboard for FSM-LLM")
        print()
        print("Features:")
        print("  - Real-time FSM conversation monitoring")
        print("  - Agent and workflow execution tracking")
        print("  - Live log streaming with filters")
        print("  - FSM definition viewer with state graph")
        print("  - Settings CRUD")
        print()
        print("Requires: fastapi, uvicorn, jinja2")
        sys.exit(CLI_EXIT_OK)

    # The dashboard starts without a model; a launch request resolves one then
    # (the request, then LLM_MODEL, else HTTP 400: there is no default model).
    # The file supplies LLM_MODEL (and keys) to those launches.
    registry = None
    try:
        apply_env_file(args)
        # EventLog(path) is lazy: a file here would start a server whose log page 500s
        log = args.event_log
        if log and os.path.exists(log) and not os.path.isdir(log):
            raise FileNotFoundError(f"--event-log {log}: not a directory")
        # A missing DIR is made by the first save (the library creates it lazily)
        if (
            args.library
            and os.path.exists(args.library)
            and not os.path.isdir(args.library)
        ):
            raise FileNotFoundError(f"--library {args.library}: not a directory")
        # The knowledge roots follow the library rule: a file is refused, a missing DIR starts
        for flag, root in (("--okf", args.okf), ("--skills", args.skills)):
            if root and os.path.exists(root) and not os.path.isdir(root):
                raise FileNotFoundError(f"{flag} {root}: not a directory")
        if args.library or args.executables:
            # DECISION plan-2026-11-28T175224-276ef57a/D-058
            # One registry serves the agent rows, the library routes and the library workflow
            # launch: the built-ins (the one default registry, as `fsm-llm-run`, with or without
            # `--library`, so a reserved id does not depend on the flag), then
            # `--executables DIR`, then `<library>/executables`, a directory the first save may still
            # have to create (`lazy=`). It is built by `instance_manager.registry`, which an
            # `InstanceManager` with a library and no attached registry calls too. Importing this
            # package already registered the `workflow` kind (the manager imports
            # `workflows.executable`), so a library workflow loads. Do NOT build a second registry
            # for the library or a second list of the built-ins.
            from .instance_manager.registry import build_executable_registry

            registry = build_executable_registry(
                [Path(args.executables)] if args.executables else [],
                Path(args.library) if args.library else None,
            )
    except (FileNotFoundError, LibraryError) as e:
        report_error("fsm-llm-monitor", f"error: {e}")
        sys.exit(CLI_EXIT_FAILURE)

    # The role file is read before the server starts, like `--library`: a bad one is one line and
    # exit 1, never a dashboard whose launches fail later. Nothing of it reads a key: a connection
    # reads its `api_key_env` variable at its first use.
    roles_catalog = None
    if args.roles:
        from .instance_manager.roles import build_role_catalog

        try:
            roles_catalog = build_role_catalog(args.roles)
        except ValueError as e:
            report_error("fsm-llm-monitor", f"error: --roles: {e}")
            sys.exit(CLI_EXIT_FAILURE)

    # Launch the web server
    try:
        import uvicorn

        from .server import app, configure
    except ImportError as e:
        print(f"Error: Could not import dependencies: {e}", file=sys.stderr)
        print(
            'Make sure deps are installed: pip install "llm-fsm[monitor]"',
            file=sys.stderr,
        )
        sys.exit(CLI_EXIT_FAILURE)

    # DECISION plan-2026-09-29T044048-3a032517/D-008
    # The single library-wide loguru disable of "fsm_llm" also silences this
    # subpackage and every other one, so the dashboard Logs page would stay
    # empty. The CLI entry point owns logging config (like runner/validator/
    # visualizer), so enable it here. Do NOT move this into InstanceManager or
    # server import: a library object must not flip global loguru state.
    from fsm_llm.logging import enable_library_logging

    enable_library_logging()

    api_key = args.api_key or os.environ.get("FSM_LLM_MONITOR_API_KEY") or None
    non_loopback = args.host not in _LOOPBACK_HOSTS
    # On a LAN/wildcard bind the Host header is the machine's address, which
    # the localhost-only allow-list would refuse.
    trusted_hosts = None
    if args.host in _WILDCARD_HOSTS:
        trusted_hosts = ["*"]
    elif non_loopback:
        trusted_hosts = [*DEFAULT_TRUSTED_HOSTS, args.host]
    configure(api_key=api_key, trusted_hosts=trusted_hosts)

    if non_loopback and api_key is None:
        print(
            f"WARNING: binding to {args.host} without an API key: anyone who can "
            "reach this port can launch agents and read conversations. Pass "
            "--api-key or set FSM_LLM_MONITOR_API_KEY.",
            file=sys.stderr,
        )

    if args.otel:
        from .otel import OTELExporter
        from .server import get_manager

        exporter = OTELExporter(service_name="fsm-llm-monitor")
        exporter.enable(get_manager().global_collector)

    if args.event_log:
        from fsm_llm.runtime import EventLog

        from .server import get_manager

        get_manager().attach_event_log(EventLog(args.event_log))

    if registry is not None:
        from .server import get_manager

        get_manager().attach_executables(registry)

    if args.library:
        from .server import get_manager

        get_manager().attach_library(args.library)

    if roles_catalog is not None:
        from .server import get_manager

        get_manager().attach_roles(roles_catalog)

    if args.okf:
        from .server import get_manager

        get_manager().attach_okf(args.okf)

    if args.skills:
        from .server import get_manager

        get_manager().attach_skills(args.skills)

    url = _browser_url(args.host, args.port)
    print(f"FSM-LLM Monitor starting at {url}")
    print("Press Ctrl+C to stop")

    if not args.no_browser:
        threading.Thread(
            target=_open_when_listening,
            args=(url, args.host, args.port),
            daemon=True,
        ).start()

    # Not uvicorn.run(): it swallows KeyboardInterrupt, so Ctrl-C would exit 0.
    server = uvicorn.Server(
        uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    )
    try:
        server.run()
    except KeyboardInterrupt:
        sys.exit(CLI_EXIT_INTERRUPTED)
    if not server.started:  # what uvicorn.run reports as a startup failure
        sys.exit(CLI_EXIT_FAILURE)


if __name__ == "__main__":
    main_cli()
