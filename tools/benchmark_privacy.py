#!/usr/bin/env python3
"""Keep reproducible benchmark reports free of workstation-specific paths."""

from __future__ import annotations

import re
import os
from collections.abc import Mapping
from pathlib import Path


_SENSITIVE_ENVIRONMENT = re.compile(
    r"(?i)(?:^|_)(?:access_key_id|access_token|api_key|client_secret|"
    r"connection_string|credentials|database_url|password|passwd|private_key|"
    r"secret|secret_access_key|session_token|token)$"
)


def sanitized_environment(
    source: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Remove credentials that local benchmark children never need."""
    values = os.environ if source is None else source
    return {
        name: value
        for name, value in values.items()
        if not _SENSITIVE_ENVIRONMENT.search(name)
    }


def _variants(path: Path) -> tuple[str, ...]:
    native = str(path.expanduser().resolve())
    return tuple(sorted({native, native.replace("\\", "/")}, key=len, reverse=True))


def scrub_local_text(value: str, repo_root: Path) -> str:
    """Replace repository/home prefixes while retaining useful diagnostics."""
    scrubbed = value
    for path, replacement in (
        (repo_root, "<repo>"),
        (Path.home(), "%USERPROFILE%"),
    ):
        for variant in _variants(path):
            scrubbed = re.sub(
                re.escape(variant), replacement, scrubbed, flags=re.IGNORECASE
            )
    # Defense in depth if a report produced elsewhere is later committed here.
    scrubbed = re.sub(
        r"(?i)\b[A-Z]:[\\/]+Users[\\/]+[^\\/\s\"']+",
        "%USERPROFILE%",
        scrubbed,
    )
    scrubbed = re.sub(r"(?i)(?<!\w)/home/[^/\s\"']+", "<HOME>", scrubbed)
    return scrubbed


def portable_path(path: Path, repo_root: Path) -> str:
    """Return a repo-relative path, never an unrelated absolute path."""
    resolved = path.expanduser().resolve()
    root = repo_root.expanduser().resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return f"<external>/{resolved.name}"
