#!/usr/bin/env python3
"""Build least-privilege environments for local inference subprocesses."""

from __future__ import annotations

import os
from collections.abc import Mapping


_SENSITIVE_NAMES = {
    "API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AZURE_STORAGE_CONNECTION_STRING",
    "DATABASE_URL",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "HF_TOKEN",
    "HUGGINGFACEHUB_API_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "OPENAI_API_KEY",
}
_SENSITIVE_SUFFIXES = (
    "_ACCESS_TOKEN",
    "_API_KEY",
    "_CLIENT_SECRET",
    "_CONNECTION_STRING",
    "_CREDENTIALS",
    "_PASSWORD",
    "_PASSWD",
    "_PRIVATE_KEY",
    "_SECRET",
    "_TOKEN",
)


def _is_sensitive(name: str) -> bool:
    normalized = name.upper()
    return normalized in _SENSITIVE_NAMES or normalized.endswith(_SENSITIVE_SUFFIXES)


def sanitized_environment(
    source: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Copy an environment without credentials unnecessary for inference."""
    values = os.environ if source is None else source
    return {name: value for name, value in values.items() if not _is_sensitive(name)}
