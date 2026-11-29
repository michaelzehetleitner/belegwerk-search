# ruff: noqa: F401 - a re-export hub: the import block below is the list of names
# that callers address on this module, so "unused import" does not apply here.
"""Read-only public query API for a built Contract B index.

The package root re-exports this public surface. Slice modules supply the
retrieval, document, geometry and structure operations that compose Index;
private implementation names remain in their defining modules."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import OrderedDict
from dataclasses import fields
from pathlib import Path

import sqlite_vec

from .documents import _DOCUMENT_COLUMNS, _DocumentsMixin
from .geometry import _GeometryMixin
from .pagination import (
    Pagination,
    PrintedPage,
    fit_pagination,
    parse_range,
    read_furniture,
)
from .query import _unicode_casefold, lexical_fold, lexical_query
from .records import _read_status
from .retrieval import _Embedder, _RetrievalMixin
from .structure import _StructureMixin
from .types import (
    Cell,
    Chunk,
    Document,
    Geometry,
    Hit,
    LexicalQuery,
    Locator,
    PageGeometry,
    QueryMetrics,
    Rendering,
    Section,
    Status,
    Table,
    TableInfo,
    TermCount,
    Twin,
    _json_list,
    _TokenData,
)
from .user_profile import UserProfile, find_data_folder, read_user_profile

_GRAM_SIZE = 8
_GRAM_CACHE_SIZE = 16
_NO_YEAR = 1 << 30
_WORD_RE = re.compile(r"\w+")
_TITLE_TAIL_RE = re.compile(r"[\W_]+$")


def _load_extension(connection: sqlite3.Connection) -> None:
    connection.enable_load_extension(True)
    try:
        sqlite_vec.load(connection)
    finally:
        connection.enable_load_extension(False)


def _twin_title(title: object) -> str:
    """A title folded for twin matching: case, whitespace and trailing punctuation."""
    return _TITLE_TAIL_RE.sub("", " ".join(_unicode_casefold(title).split()))


def _surnames(authors_json: str | bytes | None) -> frozenset[str]:
    """Case-folded last words of every creator name — the twin author overlap key."""
    names: set[str] = set()
    for creator in _json_list(authors_json):
        raw = (
            creator.get("lastName") or creator.get("name") or ""
            if isinstance(creator, dict)
            else creator
        )
        if words := _unicode_casefold(raw).split():
            names.add(words[-1])
    return frozenset(names)


def _grams(text: str) -> frozenset[int]:
    """Hashes of *every* word 8-gram of the text; a sample would understate overlap."""
    words = _WORD_RE.findall(_unicode_casefold(text))
    return frozenset(
        hash(tuple(words[start : start + _GRAM_SIZE]))
        for start in range(len(words) - _GRAM_SIZE + 1)
    )


def _edition_key(row: sqlite3.Row) -> tuple[int, int, int, str]:
    """Order a twin group best-first: DOI, then newest year, longest text, doc_id."""
    year = row[2] if row[2] is not None else -_NO_YEAR
    return (0 if row[3] else 1, -int(year), -int(row[5]), str(row[0]))


class Index(_RetrievalMixin, _DocumentsMixin, _GeometryMixin, _StructureMixin):
    """An open, read-only standalone search index."""

    def __init__(self, index_dir: str | Path, *, embedder: _Embedder | None = None):
        self._directory = Path(index_dir).expanduser().resolve()
        database = self._directory / "index.sqlite"
        if not database.is_file():
            raise FileNotFoundError(f"index does not exist: {database}")
        self._connection = sqlite3.connect(
            f"{database.as_uri()}?mode=ro", uri=True, timeout=60.0
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.create_function(
            "unicode_casefold", 1, _unicode_casefold, deterministic=True
        )
        self._connection.create_function("lexical_fold", 1, lexical_fold)
        _load_extension(self._connection)
        self._connection.execute("PRAGMA query_only=ON")
        self._connection.execute("PRAGMA busy_timeout=60000")
        chunk_columns = {
            row[1] for row in self._connection.execute("PRAGMA table_info(chunks)")
        }
        self._flags_sql = "c.flags_json" if "flags_json" in chunk_columns else "'[]'"
        document_columns = {
            row[1] for row in self._connection.execute("PRAGMA table_info(documents)")
        }
        self._pages_sql = "pages" if "pages" in document_columns else "NULL"
        self._document_sql = _DOCUMENT_COLUMNS.format(
            pages="d.pages" if "pages" in document_columns else "NULL"
        )
        self._embedder = embedder
        settings = read_user_profile()
        self._lexical_only = settings.embeddings == "off"
        self._embedding_mode = settings.embeddings
        self._ollama_url = settings.ollama_url
        self._last_query_metrics: QueryMetrics | None = None
        try:
            profile = json.loads(
                (self._directory / "profile.json").read_text(encoding="utf-8")
            )
            self._store_root = Path(profile["store_root"])
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            self._store_root = None
        self._token_cache: OrderedDict[str, _TokenData] = OrderedDict()
        self._gram_cache: OrderedDict[str, frozenset[int]] = OrderedDict()
        self._furniture_cache: OrderedDict[str, tuple[int, tuple]] = OrderedDict()

    def twins(self, doc_id: str) -> list[Twin]:
        columns = "doc_id,title,year,doi,collections_json,text_len,authors_json"
        row = self._connection.execute(
            f"SELECT {columns} FROM documents WHERE doc_id=?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(doc_id)
        title, surnames = _twin_title(row[1]), _surnames(row[6])
        if not title or not surnames:
            return []
        candidates = self._connection.execute(
            f"SELECT {columns} FROM documents WHERE doc_id<>? AND title IS NOT NULL "
            "AND min(text_len,?)*10>=max(text_len,?)*9",
            (doc_id, row[5], row[5]),
        ).fetchall()
        group = [
            other
            for other in candidates
            if _twin_title(other[1]) == title and surnames & _surnames(other[6])
        ]
        if not group:
            return []
        of_record = min([row, *group], key=_edition_key)[0]
        grams = self._gram_set(doc_id)
        return sorted(
            (
                Twin(
                    doc_id=other[0],
                    title=other[1],
                    year=other[2],
                    doi=other[3] or None,
                    collections=list(_json_list(other[4])),
                    text_len=other[5],
                    containment=(
                        len(grams & self._gram_set(other[0])) / len(grams)
                        if grams
                        else 0.0
                    ),
                    edition_of_record=other[0] == of_record,
                )
                for other in group
            ),
            key=lambda twin: (-twin.containment, twin.doc_id),
        )

    def _gram_set(self, doc_id: str) -> frozenset[int]:
        cached = self._gram_cache.pop(doc_id, None)
        if cached is None:
            cached = _grams(self._full_text(doc_id))
            if len(self._gram_cache) >= _GRAM_CACHE_SIZE:
                self._gram_cache.popitem(last=False)
        self._gram_cache[doc_id] = cached
        return cached

    def _close(self) -> None:
        self._connection.close()

    def status(self, *, refresh: bool = False) -> Status:
        readout = _read_status(self._connection, self._directory, refresh=refresh)
        return Status(**{field.name: readout[field.name] for field in fields(Status)})


def open_index(path: str | Path) -> Index:
    return Index(path)
