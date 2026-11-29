"""One loopback-only local embedding model for paper semantic search."""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

MODEL = "qwen3-embedding:0.6b"
DIMENSIONS = 1024
QUERY_INSTRUCTION = (
    "Given a search query, retrieve relevant passages that answer the query"
)
DEFAULT_URL = "http://127.0.0.1:11434"


def validate_url(value: str) -> str:
    """Local means loopback HTTP, without credentials, proxy or URL parameters."""
    if not isinstance(value, str) or not value:
        raise ValueError("embeddings.ollama.url must be http://127.0.0.1:<port>")
    parsed = urllib.parse.urlsplit(value)
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("embeddings.ollama.url has an invalid port") from error
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
        or port is None
        or not 0 < port < 65536
    ):
        raise ValueError("embeddings.ollama.url must be http://127.0.0.1:<port>")
    return value.rstrip("/")


def read_index_model(directory: Path) -> str:
    """Legacy indexes are OpenAI; new local indexes declare their exact model."""
    path = directory / "profile.json"
    profile = json.loads(path.read_text()) if path.is_file() else {}
    return str(profile.get("profile", {}).get("embed_model", "text-embedding-3-large"))
