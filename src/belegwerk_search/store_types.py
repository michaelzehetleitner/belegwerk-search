"""The Contract-A record types — one frozen dataclass per thing a paper store holds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

STORE_SCHEMA = "belegwerk/lean-paper-store.v1"
VECTOR_SCHEMA = "belegwerk/lean-vector-signal-payload.v2"
VECTOR_DIMS = 3_072
INDEX_DIMS = 1_024


class StoreError(RuntimeError):
    """The store or one of its papers violates Contract A."""


@dataclass(frozen=True)
class StoreInfo:
    root: Path
    documents: Path
    store_instance_id: str
    schema: str


@dataclass(frozen=True)
class PaperLocation:
    doc_id: str
    directory: Path
    sqlite_path: Path
    sqlite_bytes: int
    sqlite_mtime: int


@dataclass(frozen=True)
class RoleRange:
    start: int
    end: int
    pages: tuple[int, ...]
    label: str
    source: str


@dataclass(frozen=True)
class Heading:
    start: int | None
    end: int | None
    level: int | None
    text: str
    source: str
    page: int | None
    coords_raw: str | None


@dataclass(frozen=True)
class TableRecord:
    start: int | None
    end: int | None
    serialisation: str
    caption: str | None
    page: int | None


@dataclass(frozen=True)
class PageFrame:
    page: int
    media_box: tuple[float, float, float, float]
    rotate: int


@dataclass(frozen=True)
class WordRange:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text_offset: int
    text_length: int


@dataclass(frozen=True)
class LegacyChunk:
    chunk_id: str
    ordinal: int
    text_start: int
    text_end: int
    text: str
    role: str
    chunking_version: str
    retrieval_role: str
    node_role: str
    scope_label: str
    scope_label_source: str
    label_source: str
    vector_model: str | None
    heading_path: tuple[str, ...]
    pages: tuple[int, ...]
    embedding: bytes | None


@dataclass(frozen=True)
class BibliographyEntry:
    entry_id: str
    source: str
    text_start: int | None
    text_end: int | None
    authors_json: str | None
    year: int | None
    title: str | None
    venue: str | None
    doi: str | None
    raw_text: str | None
    fields_json: str


@dataclass(frozen=True)
class CitationMarker:
    record_id: str
    text_start: int | None
    text_end: int | None
    bibliography_entry_id: str | None
    text: str | None
    target: str | None


@dataclass(frozen=True)
class PaperData:
    doc_id: str
    item_key: str | None
    attachment_key: str | None
    source_sha256: str
    route: str
    built_at: str
    recipe_version: str
    text: str
    page_count: int
    paper_sqlite_bytes: int
    paper_sqlite_mtime: int
    roles: tuple[RoleRange, ...]
    headings: tuple[Heading, ...]
    tables: tuple[TableRecord, ...]
    pages: tuple[PageFrame, ...]
    words: tuple[WordRange, ...]
    chunks: tuple[LegacyChunk, ...]
    bibliography: tuple[BibliographyEntry, ...]
    citations: tuple[CitationMarker, ...]
    enum_counts: dict[str, dict[str, int]]
