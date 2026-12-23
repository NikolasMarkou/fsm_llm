"""The API-key check shared by the monitor server and `AgentServer`."""

from __future__ import annotations

import hmac
from collections.abc import Mapping

# --------------------------------------------------------------
# API Key Check (monitor server, AgentServer)
# --------------------------------------------------------------


def checked_api_key(api_key: str | None) -> str | None:
    """Return ``api_key`` unchanged; ``ValueError`` if it is empty or blank.

    Interface contract: ``None`` means "no auth" and passes through; a ``str``
    that is empty or whitespace-only raises ``ValueError``.
    """
    # Reject an empty key: accepting it authenticates an empty header (compare_digest(b"", b"") is True), mapping it to None opens the server.
    if api_key is not None and not api_key.strip():
        raise ValueError("api_key must be a non-empty string, or None for no auth")
    return api_key


def presented_api_key(headers: Mapping[str, str]) -> str | None:
    """The key a request presents: ``Authorization: Bearer <key>``, else ``X-API-Key``.

    Interface contract: ``headers`` is a case-insensitive mapping (Starlette's
    ``request.headers``) or a dict with lower-case names. A Bearer value is
    stripped; ``Authorization`` with another scheme falls through to
    ``X-API-Key``. Returns ``None`` when neither is present.
    """
    auth_header = headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[len("bearer ") :].strip()
    return headers.get("x-api-key")


def api_key_matches(token: str | None, expected: str) -> bool:
    """True when ``token`` equals ``expected``, compared in constant time.

    Interface contract: ``expected`` is a configured, already-checked key
    (``checked_api_key``). Anything but a ``str`` ``token`` (``None`` for an
    absent header, a ``bytes`` value) is refused. Never raises for any ``str``,
    non-ASCII and lone-surrogate text included.
    """
    # hmac.compare_digest, never `!=` (a plain comparison leaks the key through timing); `isinstance` first, compare_digest(None, key) raises.
    # Compare bytes, never `str`: the str overload raises on non-ASCII (an attacker header becomes a 500); `surrogateescape` encodes any header byte.
    return isinstance(token, str) and hmac.compare_digest(
        token.encode("utf-8", "surrogateescape"),
        expected.encode("utf-8", "surrogateescape"),
    )
