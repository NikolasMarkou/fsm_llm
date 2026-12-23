"""
Open Knowledge Format (OKF): a directory of markdown files with YAML frontmatter.

The format layer (OKF v0.2 of GoogleCloudPlatform/open-knowledge-format, pre-1.0
and mutable). OKF text is untrusted third-party prose: content never raises (a
problem becomes an ``OKFIssue``), nothing a document names is executed, unknown
keys are kept. The trust tier is a CLAIM the bundle makes about itself (a free
``verified[].by`` string), advisory only, never authorization.

``bundle_from_memory_entries`` is not re-exported here: import it from
``fsm_llm.okf.memory_export``. The text helpers (``strip_unsafe_text``,
``capped_line`` and the others) live in ``fsm_llm.text`` and are re-exported here.

This ``__init__`` is the one import surface of the package (a static ``__all__``);
a private name is imported from the module that defines it.
"""

from __future__ import annotations

from fsm_llm.core.definitions import OKFError
from fsm_llm.text import (
    capped_issues,
    capped_line,
    capped_note,
    iso_utc,
    strip_unsafe_text,
    text_page,
)

from .bundle import OKFBundle, incomplete_note
from .checker import check_bundle
from .editing import (
    bundle_path,
    check_concept_text,
    create_bundle,
    delete_concept_file,
    list_bundles,
    read_concept_file,
    save_concept_file,
)
from .loader import load_bundle
from .models import (
    INCOMPLETE_CODES,
    OKFConcept,
    OKFIssue,
    OKFLimits,
    TrustTier,
    parse_okf_datetime,
)
from .parser import parse_concept_text
from .reading import body_page, close_ids
from .writer import has_lone_surrogate, write_bundle, writes_within_caps

__all__ = [
    "INCOMPLETE_CODES",
    "OKFBundle",
    "OKFConcept",
    "OKFError",
    "OKFIssue",
    "OKFLimits",
    "TrustTier",
    "body_page",
    "bundle_path",
    "capped_issues",
    "capped_line",
    "capped_note",
    "check_bundle",
    "check_concept_text",
    "close_ids",
    "create_bundle",
    "delete_concept_file",
    "has_lone_surrogate",
    "incomplete_note",
    "iso_utc",
    "list_bundles",
    "load_bundle",
    "parse_concept_text",
    "parse_okf_datetime",
    "read_concept_file",
    "save_concept_file",
    "strip_unsafe_text",
    "text_page",
    "write_bundle",
    "writes_within_caps",
]
