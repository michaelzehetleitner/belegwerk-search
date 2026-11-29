"""The Contract-B result types — every dataclass the door and the CLI receive.

Field order is part of the contract: callers construct these positionally.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Hit:
    doc_id: str
    chunk_id: str
    score: float
    rank: int
    lexical_rank: int | None
    semantic_rank: int | None
    snippet: str
    pages: list[int]
    heading_path: list[str]
    item_key: str | None
    title: str | None
    flags: list[str]


@dataclass(frozen=True, slots=True)
class TermCount:
    """How many chunks one query term matches on its own, under the call's filters."""

    term: str
    chunks: int


@dataclass(frozen=True, slots=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    text_start: int
    text_end: int
    role: str
    pages: list[int]
    heading_path: list[str]
    flags: list[str]


@dataclass(frozen=True, slots=True)
class Document:
    doc_id: str
    item_key: str | None
    title: str | None
    authors: list[object]
    year: int | None
    source_pdf_sha256: str | None
    route: str | None
    recipe_version: str | None
    state: str
    text_len: int
    page_count: int
    source_pdf: Path | None
    collections: list[str]
    venue: str | None
    doi: str | None
    pages: str | None
    chunk_count: int


@dataclass(frozen=True, slots=True)
class PageGeometry:
    page_index: int
    page_label: str
    width: float
    height: float
    rects: list[list[float]]
    union: list[float]


@dataclass(frozen=True, slots=True)
class Geometry:
    doc_id: str
    pdf_sha256: str
    page_count: int
    pages: list[PageGeometry]


@dataclass(frozen=True, slots=True)
class Rendering:
    png: bytes
    page_index: int
    page_label: str
    width_px: int
    height_px: int
    clip: list[float]
    pdf_sha256: str


@dataclass(frozen=True, slots=True)
class Cell:
    row: int
    column: int
    row_header: str
    column_header: str
    value: str
    bbox: list[float]
    page_index: int


@dataclass(frozen=True, slots=True)
class TableInfo:
    index: int
    label: str | None
    caption: str | None
    page_index: int
    page_label: str
    bbox: list[float]
    rows: int
    columns: int
    cells: int
    header_quality: str


@dataclass(frozen=True, slots=True)
class Table(TableInfo):
    row_headers: list[str]
    column_headers: list[str]
    cells: list[Cell]


@dataclass(frozen=True, slots=True)
class Locator:
    text_start: int
    text_end: int
    pages: list[int]
    exact: bool


@dataclass(frozen=True, slots=True)
class Section:
    index: int
    heading_path: list[str]
    text_start: int
    text_end: int
    pages: list[int]
    chunk_count: int


@dataclass(frozen=True, slots=True)
class Twin:
    doc_id: str
    title: str | None
    year: int | None
    doi: str | None
    collections: list[str]
    text_len: int
    containment: float
    edition_of_record: bool


@dataclass(frozen=True, slots=True)
class Status:
    profile: str | None
    documents: dict[str, int]
    chunks: int
    vectors: int
    bytes: int
    last_build: dict[str, object] | None
    spend_eur: float
    retrieval_roles: dict[str, int]
    chunk_roles: dict[str, int]
    chunking_versions: dict[str, int]
    bibliography_sources: dict[str, int]
    document_routes: dict[str, int]
    recipe_versions: dict[str, int]
    vector_models: dict[str, int]
    node_roles: dict[str, int]
    scope_labels: dict[str, int]
    label_sources: dict[str, int]
    scope_label_sources: dict[str, int]
    store_enums: dict[str, dict[str, int]]


@dataclass(frozen=True, slots=True)
class QueryMetrics:
    mode: str
    latency_ms: float
    input_tokens: int
    spend_usd: float


@dataclass(frozen=True, slots=True)
class LexicalQuery:
    """The interpretation of a lexical query string, for a caller that wants to show it.

    `terms` are the terms as applied — a prefix term keeps its trailing `*`, a term
    whose `*` was not honoured (stem below three characters, or a `*` inside a word)
    does not. `match` is the FTS5 MATCH expression, or None when nothing is searchable.
    """

    terms: tuple[str, ...]
    match: str | None


@dataclass(slots=True)
class _Candidate:
    rowid: int
    doc_id: str
    chunk_id: str
    score: float
    snippet: str
    pages: list[int]
    heading_path: list[str]
    item_key: str | None
    title: str | None
    flags: list[str]
    lexical_rank: int | None = None
    semantic_rank: int | None = None


@dataclass(frozen=True, slots=True)
class _TokenData:
    pdf_sha256: str
    words: tuple[tuple[int, float, float, float, float, int, int], ...]
    page_sizes: dict[int, tuple[float, float]]


def _json_list(value: str | bytes | None) -> list:
    """Decode a stored JSON column into a list; anything else reads as empty."""
    if not value:
        return []
    decoded = json.loads(value)
    return decoded if isinstance(decoded, list) else []
