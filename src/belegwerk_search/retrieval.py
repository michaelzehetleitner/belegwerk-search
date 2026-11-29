"""Lexical FTS5 retrieval, semantic nearest-neighbour retrieval and query fusion.

Alternative phrasings each run their own semantic ranking, allowing retrieval
across languages. A chunk stands by its best rank in any list, with ties broken
by the sum of ranks; scores from different query languages are not directly
compared."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from ._env import load_openai_api_key
from .build.ollama import OllamaProvider
from .ollama import MODEL as OLLAMA_MODEL
from .ollama import read_index_model
from .query import _atom, _filters, _match_expression, _query_parts, lexical_fold
from .types import Hit, QueryMetrics, TermCount, _Candidate, _json_list

_MODEL = "text-embedding-3-large"
_FULL_DIMS = 3_072
_INDEX_DIMS = 1_024
_RRF_K = 60
_PER_DOC_CANDIDATES = 4_096
_USD_PER_MILLION_TOKENS = 0.13
_DEFAULT_ROLES = ("body", "table", "figure", "formula", "footnote", "caption")


class _Embedder(Protocol):
    def __call__(self, text: str) -> tuple[object, int, float]: ...


class _OpenAIEmbedder:
    def __init__(self) -> None:
        from openai import OpenAI

        load_openai_api_key()
        self._client = OpenAI()

    def __call__(self, text: str) -> tuple[object, int, float]:
        response = self._client.embeddings.create(
            model=_MODEL,
            input=text,
            dimensions=_FULL_DIMS,
            encoding_format="float",
        )
        tokens = int(response.usage.total_tokens)
        return (
            response.data[0].embedding,
            tokens,
            (tokens * _USD_PER_MILLION_TOKENS / 1_000_000),
        )


def _plain_snippet(text: str, query: str, width: int = 220) -> str:
    words = re.findall(r"\w+", lexical_fold(query))
    lowered = lexical_fold(text).casefold()
    offsets = [lowered.find(word.casefold()) for word in words]
    found = min((offset for offset in offsets if offset >= 0), default=0)
    start = max(0, found - width // 3)
    end = min(len(text), start + width)
    return ("…" if start else "") + text[start:end] + ("…" if end < len(text) else "")


def _profile_vector_dtype(directory: Path) -> str:
    try:
        profile = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
        dtype = str(profile["profile"]["vector_dtype"])
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return "float32"
    if dtype not in {"float32", "int8"}:
        raise ValueError(f"unsupported profile vector_dtype {dtype!r}")
    return dtype


class _RetrievalMixin:
    """`Index.search` and the legs behind it. Mixed into `Index`; never used alone."""

    _connection: sqlite3.Connection
    _directory: Path
    _flags_sql: str
    _embedder: _Embedder | None
    _last_query_metrics: QueryMetrics | None
    _lexical_only: bool = False  # features.embeddings = "off" (Contract F), set at open

    def term_counts(
        self,
        query: str,
        *,
        doc_ids: list[str] | None = None,
        item_keys: list[str] | None = None,
        collection: str | None = None,
        section: str | None = None,
        roles: tuple[str, ...] | None = None,
    ) -> tuple[TermCount, ...]:
        """Count chunks matched by each query term under the same filters as the search.

        A common OR term can hide that a rarer term matched nothing. One FTS count
        per term makes that difference visible without changing search results."""

        selected_roles = _DEFAULT_ROLES if roles is None else roles
        selected = _filters(doc_ids, item_keys, collection, section, selected_roles)
        parts = _query_parts(query)
        if selected is None or not parts:
            return ()
        filter_sql, values = selected
        where = f" AND {filter_sql}" if filter_sql else ""
        sql = (
            "SELECT COUNT(*) FROM chunks_fts "
            "JOIN chunks c ON c.rowid=chunks_fts.rowid "
            "JOIN documents d ON d.doc_id=c.doc_id "
            f"WHERE chunks_fts MATCH ?{where}"
        )
        counts: list[TermCount] = []
        for part in parts:
            atom = _atom(part)
            row = self._connection.execute(sql, [atom, *values]).fetchone()
            label = part[0] if len(part) == 1 else atom
            counts.append(TermCount(label, int(row[0]) if row else 0))
        return tuple(counts)

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        limit: int = 20,
        doc_ids: list[str] | None = None,
        item_keys: list[str] | None = None,
        collection: str | None = None,
        section: str | None = None,
        roles: tuple[str, ...] | None = None,
        all_terms: bool = False,
        per_doc: int | None = None,
        also: list[str] | None = None,
    ) -> list[Hit]:
        if mode not in {"lexical", "semantic", "hybrid"}:
            raise ValueError("mode must be lexical, semantic, or hybrid")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if per_doc is not None and per_doc < 1:
            raise ValueError("per_doc must be at least 1")
        if self._lexical_only:
            mode = "lexical"  # stated, not silent: QueryMetrics.mode says what ran
        started = time.perf_counter()
        tokens = 0
        spend = 0.0
        selected_roles = _DEFAULT_ROLES if roles is None else roles
        filters = (doc_ids, item_keys, collection, section, selected_roles)
        phrasings = [query] + [text for text in (also or []) if text.strip()]
        if not query.strip() or doc_ids == [] or item_keys == [] or not selected_roles:
            candidates: list[_Candidate] = []
        elif mode == "lexical":
            candidates = self._lexical(
                query, _PER_DOC_CANDIDATES if per_doc else limit, filters, all_terms
            )
            candidates = self._cap_per_doc(candidates, per_doc)
        elif mode == "semantic":
            candidates, tokens, spend = self._semantic_phrasings(
                phrasings,
                _PER_DOC_CANDIDATES if per_doc else limit,
                _PER_DOC_CANDIDATES if per_doc else min(4 * limit, 4_096),
                filters,
            )
            candidates = self._cap_per_doc(candidates, per_doc)
        else:
            leg_limit = _PER_DOC_CANDIDATES if per_doc else 4 * limit
            lexical = self._cap_per_doc(
                self._lexical(query, leg_limit, filters, all_terms), per_doc
            )
            semantic, tokens, spend = self._semantic_phrasings(
                phrasings, leg_limit, min(leg_limit, 4_096), filters
            )
            semantic = self._cap_per_doc(semantic, per_doc)
            candidates = self._cap_per_doc(
                self._fuse(lexical, semantic, leg_limit if per_doc else limit), per_doc
            )
        self._last_query_metrics = QueryMetrics(
            mode, (time.perf_counter() - started) * 1_000, tokens, spend
        )
        return [
            Hit(
                candidate.doc_id,
                candidate.chunk_id,
                candidate.score,
                rank,
                candidate.lexical_rank,
                candidate.semantic_rank,
                candidate.snippet,
                candidate.pages,
                candidate.heading_path,
                candidate.item_key,
                candidate.title,
                candidate.flags,
            )
            for rank, candidate in enumerate(candidates[:limit], 1)
        ]

    def _lexical(
        self,
        query: str,
        limit: int,
        filters: tuple[
            list[str] | None,
            list[str] | None,
            str | None,
            str | None,
            tuple[str, ...],
        ],
        all_terms: bool,
    ) -> list[_Candidate]:
        parts = _query_parts(query)
        match = _match_expression(parts, all_terms=all_terms)
        selected = _filters(*filters)
        if not match or selected is None:
            return []
        filter_sql, values = selected
        where = f" AND {filter_sql}" if filter_sql else ""
        sql = (
            "SELECT c.rowid,c.doc_id,c.chunk_id,-rank AS score,"
            "c.text,c.pages_json,c.heading_path_json,d.item_key,d.title,"
            f"{self._flags_sql} "
            "FROM chunks_fts JOIN chunks c ON c.rowid=chunks_fts.rowid "
            "JOIN documents d ON d.doc_id=c.doc_id "
            f"WHERE chunks_fts MATCH ?{where} ORDER BY rank,c.rowid LIMIT ?"
        )
        rows = self._connection.execute(sql, [match, *values, limit]).fetchall()
        candidates = [self._candidate(row, query) for row in rows]
        for rank, candidate in enumerate(candidates, 1):
            candidate.lexical_rank = rank
        return candidates

    def _semantic(
        self,
        query: str,
        output_limit: int,
        knn_k: int,
        filters: tuple[
            list[str] | None,
            list[str] | None,
            str | None,
            str | None,
            tuple[str, ...],
        ],
    ) -> tuple[list[_Candidate], int, float]:
        selected = _filters(*filters)
        if selected is None:
            return [], 0, 0.0
        filter_sql, filter_values = selected
        if (
            self._connection.execute(
                "SELECT 1 FROM chunks c JOIN documents d ON d.doc_id=c.doc_id "
                "JOIN vectors v ON v.chunk_rowid=c.rowid "
                f"WHERE {filter_sql} LIMIT 1",
                filter_values,
            ).fetchone()
            is None
        ):
            return [], 0, 0.0
        vector, tokens, spend = self._embed(query)
        constraint = ""
        if filter_sql:
            subquery = (
                "SELECT c.rowid FROM chunks c JOIN documents d ON d.doc_id=c.doc_id "
                f"WHERE {filter_sql}"
            )
            constraint = f" AND v.chunk_rowid IN ({subquery})"
        query_vector = (
            "vec_int8(?)" if _profile_vector_dtype(self._directory) == "int8" else "?"
        )
        rows = self._connection.execute(
            "SELECT c.rowid,c.doc_id,c.chunk_id,1.0/(1.0+v.distance) AS score,"
            "c.text AS snippet,c.pages_json,c.heading_path_json,d.item_key,d.title,"
            f"{self._flags_sql} "
            "FROM vectors v JOIN chunks c ON c.rowid=v.chunk_rowid "
            "JOIN documents d ON d.doc_id=c.doc_id "
            f"WHERE v.embedding MATCH {query_vector} AND k=?{constraint} "
            "ORDER BY v.distance,c.rowid LIMIT ?",
            [vector, knn_k, *filter_values, output_limit],
        ).fetchall()
        candidates = [self._candidate(row, query) for row in rows]
        for rank, candidate in enumerate(candidates, 1):
            candidate.semantic_rank = rank
        return candidates, tokens, spend

    def _semantic_phrasings(
        self,
        phrasings: list[str],
        output_limit: int,
        knn_k: int,
        filters: tuple[
            list[str] | None,
            list[str] | None,
            str | None,
            str | None,
            tuple[str, ...],
        ],
    ) -> tuple[list[_Candidate], int, float]:
        """The semantic leg over one or more phrasings; see the module docstring."""
        if len(phrasings) == 1:
            return self._semantic(phrasings[0], output_limit, knn_k, filters)
        tokens_total = 0
        spend_total = 0.0
        best: dict[int, _Candidate] = {}
        best_rank: dict[int, int] = {}
        rank_sum: dict[int, int] = {}
        for phrasing in phrasings:
            candidates, tokens, spend = self._semantic(
                phrasing, output_limit, knn_k, filters
            )
            tokens_total += tokens
            spend_total += spend
            for candidate in candidates:
                rank = candidate.semantic_rank or 0
                rank_sum[candidate.rowid] = rank_sum.get(candidate.rowid, 0) + rank
                if candidate.rowid not in best or rank < best_rank[candidate.rowid]:
                    best[candidate.rowid] = candidate
                    best_rank[candidate.rowid] = rank
        fused = sorted(
            best.values(),
            key=lambda item: (best_rank[item.rowid], rank_sum[item.rowid], item.rowid),
        )[:output_limit]
        for rank, candidate in enumerate(fused, 1):
            candidate.semantic_rank = rank
            candidate.score = 1.0 / best_rank[candidate.rowid]
        return fused, tokens_total, spend_total

    def _embed(self, query: str) -> tuple[bytes, int, float]:
        model = read_index_model(self._directory)
        local = model == OLLAMA_MODEL
        expected_model = OLLAMA_MODEL if self._embedding_mode == "ollama" else _MODEL
        if model != expected_model:
            raise ValueError(
                "index embedding model differs from the selected provider; choose its matching index"
            )
        if self._embedder is None:
            self._embedder = (
                OllamaProvider(self._ollama_url).embed_query
                if local
                else _OpenAIEmbedder()
            )
        values, tokens, spend = self._embedder(query)
        full = np.asarray(values, dtype=np.float32)
        dimensions = _INDEX_DIMS if local else _FULL_DIMS
        if full.shape != (dimensions,):
            raise ValueError(f"query embedding must contain {dimensions} values")
        head = full[:_INDEX_DIMS].copy()
        norm = float(np.linalg.norm(head))
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("query embedding head has no finite nonzero norm")
        head /= norm
        if _profile_vector_dtype(self._directory) == "int8":
            return (
                np.rint(head * 127.0).astype(np.int8).tobytes(),
                int(tokens),
                float(spend),
            )
        return head.astype("<f4", copy=False).tobytes(), int(tokens), float(spend)

    @staticmethod
    def _candidate(row: sqlite3.Row, query: str | None = None) -> _Candidate:
        snippet = str(row[4])
        if query is not None:
            snippet = _plain_snippet(snippet, query)
        return _Candidate(
            int(row[0]),
            str(row[1]),
            str(row[2]),
            float(row[3]),
            snippet,
            list(_json_list(row[5])),
            list(_json_list(row[6])),
            row[7],
            row[8],
            list(_json_list(row[9])),
        )

    @staticmethod
    def _cap_per_doc(
        candidates: list[_Candidate], per_doc: int | None
    ) -> list[_Candidate]:
        if per_doc is None:
            return candidates
        counts: dict[str, int] = {}
        kept: list[_Candidate] = []
        for candidate in candidates:
            count = counts.get(candidate.doc_id, 0)
            if count < per_doc:
                kept.append(candidate)
                counts[candidate.doc_id] = count + 1
        return kept

    @staticmethod
    def _fuse(
        lexical: list[_Candidate], semantic: list[_Candidate], limit: int
    ) -> list[_Candidate]:
        combined: dict[int, _Candidate] = {}
        for source in (lexical, semantic):
            for candidate in source:
                current = combined.get(candidate.rowid)
                if current is None:
                    current = candidate
                    current.score = 0.0
                    combined[candidate.rowid] = current
                if candidate.lexical_rank is not None:
                    current.lexical_rank = candidate.lexical_rank
                if candidate.semantic_rank is not None:
                    current.semantic_rank = candidate.semantic_rank
        for candidate in combined.values():
            candidate.score = sum(
                1.0 / (_RRF_K + rank)
                for rank in (candidate.lexical_rank, candidate.semantic_rank)
                if rank is not None
            )
        return sorted(combined.values(), key=lambda item: (-item.score, item.rowid))[
            :limit
        ]
