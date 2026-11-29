"""One paper's rows: written, replaced, deleted, and counted for the §B.8 readout."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from .build.cut_adapter import PaperCut
from .build.cut_adapter import chunk_id as cut_chunk_id
from .build.cut_adapter import chunk_text as cut_chunk_text
from .schema import READER_VERSION, _directory_bytes
from .store import PaperData, PaperLocation


def _delete_document_rows(connection: sqlite3.Connection, doc_id: str) -> None:
    rowids = connection.execute(
        "SELECT rowid FROM chunks WHERE doc_id=?", (doc_id,)
    ).fetchall()
    connection.executemany(
        "DELETE FROM vectors WHERE chunk_rowid=?", ((row[0],) for row in rowids)
    )
    connection.execute("DELETE FROM bibliography WHERE doc_id=?", (doc_id,))
    connection.execute("DELETE FROM page_ranges WHERE doc_id=?", (doc_id,))
    connection.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
    connection.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))


def _write_paper(
    connection: sqlite3.Connection,
    paper: PaperData,
    cut_result: PaperCut | None = None,
    reader_version: str = READER_VERSION,
) -> tuple[int, int]:
    vector_count = (
        0 if cut_result else sum(chunk.embedding is not None for chunk in paper.chunks)
    )
    semantic_chunks = [
        chunk
        for chunk in paper.chunks
        if chunk.retrieval_role != "bibliography_reference"
    ]
    if cut_result is not None:
        if cut_result.receipt.counts["crossings"] != 0:
            raise ValueError("cutter returned a chunk crossing an anchored heading")
        state = "lexical_only"
    elif not paper.text:
        state = "empty_text"
    elif semantic_chunks and all(
        chunk.embedding is not None for chunk in semantic_chunks
    ):
        state = "indexed"
    else:
        state = "lexical_only"
    now = datetime.now(UTC).isoformat()
    connection.execute("BEGIN IMMEDIATE")
    try:
        existing = connection.execute(
            "SELECT item_key,title,authors_json,year,collections_json,venue,doi,pages "
            "FROM documents WHERE doc_id=?",
            (paper.doc_id,),
        ).fetchone()
        metadata = (
            tuple(existing)[1:]
            if existing is not None and existing[0] == paper.item_key
            else (None,) * 7
        )
        _delete_document_rows(connection, paper.doc_id)
        connection.execute(
            """
            INSERT INTO documents(
                doc_id, item_key, attachment_key, source_sha256, route, built_at,
                recipe_version, text_len, page_count, paper_sqlite_bytes, paper_sqlite_mtime,
                state, error, title, authors_json, year, collections_json, venue, doi, pages,
                indexed_at, text, enum_counts_json, reader_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                paper.doc_id,
                paper.item_key,
                paper.attachment_key,
                paper.source_sha256,
                paper.route,
                paper.built_at,
                paper.recipe_version,
                len(paper.text),
                paper.page_count,
                paper.paper_sqlite_bytes,
                paper.paper_sqlite_mtime,
                state,
                *metadata,
                now,
                paper.text.encode("utf-8"),
                json.dumps(paper.enum_counts, ensure_ascii=False, sort_keys=True),
                reader_version,
            ),
        )
        vectors: list[tuple[int, bytes]] = []
        stored_chunks: list[tuple[object, ...]] = []
        if cut_result is None:
            stored_chunks = [
                (
                    chunk.chunk_id,
                    chunk.ordinal,
                    chunk.text_start,
                    chunk.text_end,
                    chunk.text,
                    chunk.role,
                    chunk.chunking_version,
                    chunk.retrieval_role,
                    chunk.node_role,
                    chunk.scope_label,
                    chunk.scope_label_source,
                    chunk.label_source,
                    chunk.vector_model,
                    json.dumps(chunk.heading_path, ensure_ascii=False),
                    json.dumps(chunk.pages),
                    "[]",
                    "[]",
                    chunk.embedding,
                )
                for chunk in paper.chunks
            ]
        else:
            cutter_id = cut_result.receipt.cutter_id  # CutConfig.cutter_id
            for ordinal, chunk in enumerate(cut_result.chunks):
                ranges = chunk.ranges
                if not ranges or any(
                    start < 0 or start >= end or end > len(paper.text)
                    for start, end in ranges
                ):
                    raise ValueError(f"cutter returned invalid ranges: {ranges!r}")
                text = cut_chunk_text(paper, chunk)
                stored_chunks.append(
                    (
                        cut_chunk_id(paper.doc_id, ordinal, chunk, cutter_id),
                        ordinal,
                        min(start for start, _ in ranges),
                        max(end for _, end in ranges),
                        text,
                        chunk.role,
                        cutter_id,
                        "bibliography_reference"
                        if chunk.role == "bibliography"
                        else "retrievable",
                        chunk.role,
                        "unknown",
                        "unknown",
                        "belegwerk-cutter",
                        None,
                        json.dumps(chunk.heading_path, ensure_ascii=False),
                        json.dumps(chunk.pages),
                        json.dumps(ranges),
                        json.dumps(chunk.flags),
                        None,
                    )
                )
        for stored in stored_chunks:
            cursor = connection.execute(
                """
                INSERT INTO chunks(
                    doc_id, chunk_id, ordinal, text_start, text_end, text, role,
                    chunking_version, retrieval_role, node_role, scope_label, scope_label_source,
                    label_source, vector_model,
                    heading_path_json, pages_json, ranges_json, flags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    paper.doc_id,
                    *stored[:-1],
                ),
            )
            if stored[-1] is not None:
                vectors.append((cursor.lastrowid, stored[-1]))
        connection.executemany(
            "INSERT INTO vectors(chunk_rowid, embedding) VALUES (?, ?)", vectors
        )
        connection.executemany(
            """
            INSERT INTO bibliography(
                doc_id, entry_id, source, text_start, text_end, authors_json, year, title,
                venue, doi, raw_text, fields_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    paper.doc_id,
                    entry.entry_id,
                    entry.source,
                    entry.text_start,
                    entry.text_end,
                    entry.authors_json,
                    entry.year,
                    entry.title,
                    entry.venue,
                    entry.doi,
                    entry.raw_text,
                    entry.fields_json,
                )
                for entry in paper.bibliography
            ),
        )
        merged_page_ranges: dict[tuple[int, int], set[int]] = {}
        for role in paper.roles:
            if role.pages:
                merged_page_ranges.setdefault((role.start, role.end), set()).update(
                    role.pages
                )
        connection.executemany(
            "INSERT INTO page_ranges(doc_id, text_start, text_end, pages_json) "
            "VALUES (?, ?, ?, ?)",
            (
                (paper.doc_id, start, end, json.dumps(sorted(pages)))
                for (start, end), pages in sorted(merged_page_ranges.items())
            ),
        )
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    return len(stored_chunks), vector_count


def _write_failure(
    connection: sqlite3.Connection,
    location: PaperLocation,
    error: BaseException,
    built_at: str | None,
    reader_version: str,
) -> None:
    connection.execute("BEGIN IMMEDIATE")
    try:
        _delete_document_rows(connection, location.doc_id)
        connection.execute(
            """
            INSERT INTO documents(
                doc_id, item_key, attachment_key, source_sha256, route, built_at,
                recipe_version, text_len, page_count, paper_sqlite_bytes, paper_sqlite_mtime,
                state, error, title, authors_json, year, collections_json, venue, doi, pages,
                indexed_at, text, enum_counts_json, reader_version
            ) VALUES (?, NULL, NULL, NULL, NULL, ?, NULL, 0, 0, ?, ?, 'failed', ?,
                      NULL, NULL, NULL, NULL, NULL, NULL, NULL, ?, X'', '{}', ?)
            """,
            (
                location.doc_id,
                built_at,
                location.sqlite_bytes,
                location.sqlite_mtime,
                f"{type(error).__name__}: {error}",
                datetime.now(UTC).isoformat(),
                reader_version,
            ),
        )
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


def remove_document(connection: sqlite3.Connection, doc_id: str) -> bool:
    exists = connection.execute(
        "SELECT 1 FROM documents WHERE doc_id=?", (doc_id,)
    ).fetchone()
    if exists is None:
        return False
    connection.execute("BEGIN IMMEDIATE")
    try:
        _delete_document_rows(connection, doc_id)
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    return True


def _group_counts(
    connection: sqlite3.Connection,
    table: str,
    column: str,
    *,
    nonnull: bool = False,
    unknown_null: bool = False,
) -> dict[str, int]:
    expression = f"COALESCE({column},'unknown')" if unknown_null else column
    where = f" WHERE {column} IS NOT NULL" if nonnull else ""
    return {
        str(row[0]): int(row[1])
        for row in connection.execute(
            f"SELECT {expression},count(*) FROM {table}{where} GROUP BY {expression}"
        )
    }


def _collect_status_counts(connection: sqlite3.Connection) -> dict[str, object]:
    states = {
        str(row["state"]): int(row["count"])
        for row in connection.execute(
            "SELECT state, count(*) AS count FROM documents GROUP BY state"
        )
    }
    for state in ("indexed", "lexical_only", "empty_text", "failed"):
        states.setdefault(state, 0)
    enums: dict[str, dict[str, int]] = {}
    for row in connection.execute(
        "SELECT enum_counts_json FROM documents WHERE state!='failed'"
    ):
        for name, values in json.loads(row[0]).items():
            target = enums.setdefault(name, {})
            for value, count in values.items():
                target[value] = target.get(value, 0) + int(count)
    groups = {
        "retrieval_roles": ("chunks", "retrieval_role", False, False),
        "chunk_roles": ("chunks", "role", False, False),
        "chunking_versions": ("chunks", "chunking_version", False, False),
        "bibliography_sources": ("bibliography", "source", False, True),
        "document_routes": ("documents", "route", True, False),
        "recipe_versions": ("documents", "recipe_version", True, False),
        "vector_models": ("chunks", "vector_model", True, False),
        "node_roles": ("chunks", "node_role", False, False),
        "scope_labels": ("chunks", "scope_label", False, False),
        "label_sources": ("chunks", "label_source", False, False),
        "scope_label_sources": ("chunks", "scope_label_source", False, False),
    }
    counts: dict[str, object] = {
        "documents": states,
        "chunks": int(connection.execute("SELECT count(*) FROM chunks").fetchone()[0]),
        "vectors": int(
            connection.execute("SELECT count(*) FROM vectors").fetchone()[0]
        ),
        "store_enums": enums,
    }
    counts.update(
        {
            key: _group_counts(
                connection, table, column, nonnull=nonnull, unknown_null=unknown
            )
            for key, (table, column, nonnull, unknown) in groups.items()
        }
    )
    return counts


def _read_status(
    connection: sqlite3.Connection, directory: Path, *, refresh: bool = False
) -> dict[str, object]:
    """The §B.8 readout, keyed as `Status`: cached counts (counted afresh on refresh or
    when none are cached), profile.json, bytes on disk, the larger of built and paid spend."""
    row = connection.execute(
        "SELECT value FROM meta WHERE key='status_counts'"
    ).fetchone()
    counts = (
        _collect_status_counts(connection)
        if refresh or row is None
        else json.loads(row[0])
    )
    paid = connection.execute(
        "SELECT value FROM meta WHERE key='embedding_spend_eur_paid'"
    ).fetchone()
    try:
        profile = json.loads((directory / "profile.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        profile = {}
    spend = float(profile.get("spend_eur", 0.0))
    return {
        "profile": profile.get("profile_id"),
        **counts,
        "bytes": _directory_bytes(directory),
        "last_build": profile.get("last_build"),
        "spend_eur": max(spend, float(json.loads(paid[0])) if paid else 0.0),
    }


def _update_meta_counts(connection: sqlite3.Connection) -> None:
    counts = _collect_status_counts(connection)
    values = {
        "documents_count": sum(counts["documents"].values()),
        "chunks_count": counts["chunks"],
        "vectors_count": counts["vectors"],
        "document_states": counts["documents"],
        "status_counts": counts,
    }
    connection.executemany(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        ((key, json.dumps(value, sort_keys=True)) for key, value in values.items()),
    )
    connection.commit()


def _signature(connection: sqlite3.Connection, doc_id: str) -> sqlite3.Row | None:
    return connection.execute(
        "SELECT paper_sqlite_bytes, paper_sqlite_mtime, built_at, state, "
        "enum_counts_json, reader_version "
        "FROM documents WHERE doc_id=?",
        (doc_id,),
    ).fetchone()


def _unchanged(
    current: sqlite3.Row | None,
    location: PaperLocation,
    built_at: str | None,
    reader_version: str,
) -> bool:
    return bool(
        current is not None
        and current["state"] != "failed"
        and current["paper_sqlite_bytes"] == location.sqlite_bytes
        and current["paper_sqlite_mtime"] == location.sqlite_mtime
        and current["built_at"] == built_at
        and current["enum_counts_json"] != "{}"
        and current["reader_version"] == reader_version
    )
