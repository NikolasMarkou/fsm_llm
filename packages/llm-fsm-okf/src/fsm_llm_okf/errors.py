"""The error of this package."""

from fsm_llm.core.definitions import FSMError


class OKFError(FSMError):
    """An Open Knowledge Format operation was refused.

    Raised for a missing or unreadable bundle root and for a write that would
    leave the target directory or replace a file unasked. Bundle content never
    raises it: a malformed concept becomes an ``OKFIssue`` instead.
    """
