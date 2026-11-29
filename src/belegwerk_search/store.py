"""Read Contract-A paper stores without ever opening SQLite for writing."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
import struct
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .store_types import (
    INDEX_DIMS,
    STORE_SCHEMA,
    VECTOR_DIMS,
    VECTOR_SCHEMA,
    BibliographyEntry,
    CitationMarker,
    Heading,
    LegacyChunk,
    PageFrame,
    PaperData,
    PaperLocation,
    RoleRange,
    StoreError,
    StoreInfo,
    TableRecord,
    WordRange,
)

_MARKER_RE = re.compile(r"(?m)^\[§\s+([^\]\n]+)\][^\S\n]*(?:\n|$)")


def open_store(root: str | Path) -> StoreInfo:
    root_path = Path(root).expanduser().resolve()
    try:
        raw = json.loads((root_path / "store-format.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StoreError(
            f"cannot read store-format.json at {root_path}: {exc}"
        ) from exc
    schema = raw.get("schema")
    if schema != STORE_SCHEMA:
        raise StoreError(
            f"unsupported store schema {schema!r}; expected {STORE_SCHEMA!r}"
        )
    documents_name = raw.get("documents")
    store_instance_id = raw.get("store_instance_id")
    if not isinstance(documents_name, str) or not isinstance(store_instance_id, str):
        raise StoreError(
            "store-format.json needs string documents and store_instance_id"
        )
    if documents_name != "documents":
        raise StoreError(
            f"unsupported documents path {documents_name!r}; Contract A requires 'documents'"
        )
    documents = root_path / documents_name
    if not documents.is_dir():
        raise StoreError(f"store documents directory does not exist: {documents}")
    return StoreInfo(root_path, documents, store_instance_id, schema)


def iter_papers(store: StoreInfo) -> Iterable[PaperLocation]:
    for directory in sorted(store.documents.iterdir(), key=lambda path: path.name):
        if (
            not directory.name.startswith("zot_")
            or directory.is_symlink()
            or not directory.is_dir()
        ):
            continue
        sqlite_path = directory / "paper.sqlite"
        if sqlite_path.is_symlink() or not sqlite_path.is_file():
            continue
        stat = sqlite_path.stat()
        yield PaperLocation(
            directory.name,
            directory,
            sqlite_path,
            stat.st_size,
            stat.st_mtime_ns,
        )


def locate_paper(store: StoreInfo, doc_id: str) -> PaperLocation:
    if not doc_id.startswith("zot_") or "/" in doc_id or "\\" in doc_id:
        raise StoreError(f"invalid document id: {doc_id!r}")
    directory = store.documents / doc_id
    sqlite_path = directory / "paper.sqlite"
    if directory.is_symlink() or sqlite_path.is_symlink() or not sqlite_path.is_file():
        raise StoreError(f"document not found: {doc_id}")
    stat = sqlite_path.stat()
    return PaperLocation(doc_id, directory, sqlite_path, stat.st_size, stat.st_mtime_ns)


def _connect_read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def read_built_at(location: PaperLocation) -> str:
    try:
        with _connect_read_only(location.sqlite_path) as connection:
            rows = connection.execute("SELECT built_at FROM receipt").fetchmany(2)
    except (OSError, sqlite3.Error) as exc:
        raise StoreError(
            f"{location.doc_id}: cannot read receipt.built_at: {exc}"
        ) from exc
    if len(rows) != 1:
        raise StoreError(
            f"{location.doc_id}: receipt has {len(rows)} rows; "
            "Contract A requires exactly one"
        )
    row = rows[0]
    if not isinstance(row["built_at"], str):
        raise StoreError(f"{location.doc_id}: receipt has no built_at")
    return row["built_at"]


def read_source_file(
    location: PaperLocation,
) -> tuple[str | None, str | None, str | None]:
    """`receipt.source_name, source_folder, source_root` (A.3 amendment 2026-10-11).

    A store built before the amendment lacks the columns: each missing one is NULL."""
    names = ("source_name", "source_folder", "source_root")
    try:
        with _connect_read_only(location.sqlite_path) as connection:
            have = {row[1] for row in connection.execute("PRAGMA table_info(receipt)")}
            columns = ", ".join(name if name in have else "NULL" for name in names)
            row = connection.execute(f"SELECT {columns} FROM receipt").fetchone()
    except (OSError, sqlite3.Error) as exc:
        raise StoreError(f"{location.doc_id}: cannot read receipt: {exc}") from exc
    values = tuple(row) if row is not None else (None,) * 3
    name, folder, root = (value if isinstance(value, str) else None for value in values)
    return name, folder, root


def _json_blob(value: bytes | str | None, *, label: str) -> dict[str, Any]:
    if value is None:
        raise StoreError(f"missing JSON payload for {label}")
    try:
        raw = value.decode("utf-8") if isinstance(value, bytes) else value
        decoded = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StoreError(f"invalid JSON payload for {label}: {exc}") from exc
    if not isinstance(decoded, dict):
        raise StoreError(f"JSON payload for {label} is not an object")
    return decoded


def _read_roles(connection: sqlite3.Connection) -> tuple[RoleRange, ...]:
    roles: list[RoleRange] = []
    rows = connection.execute(
        "SELECT text_start, text_end, role, source, payload FROM structure "
        "WHERE kind='role' AND source='docling' ORDER BY text_start, ordinal"
    )
    for row in rows:
        if row["text_start"] is None or row["text_end"] is None:
            continue
        payload = _json_blob(row["payload"], label="role")
        item = payload.get("item")
        pages: set[int] = set()
        if isinstance(item, dict):
            provenance = item.get("prov", [])
            if isinstance(provenance, list):
                for prov in provenance:
                    if isinstance(prov, dict) and isinstance(prov.get("page_no"), int):
                        pages.add(prov["page_no"] - 1)
        roles.append(
            RoleRange(
                int(row["text_start"]),
                int(row["text_end"]),
                tuple(sorted(pages)),
                str(row["role"]) if row["role"] is not None else "other",
                str(row["source"]),
            )
        )
    return tuple(roles)


def _read_headings(connection: sqlite3.Connection, text: str) -> tuple[Heading, ...]:
    headings: list[Heading] = []
    rows = connection.execute(
        "SELECT text_start, text_end, source, payload, page_index FROM structure "
        "WHERE kind='heading' ORDER BY ordinal"
    )
    for row in rows:
        start = row["text_start"]
        end = row["text_end"]
        payload = _json_blob(row["payload"], label="heading")
        level = payload.get("level")
        source = str(row["source"])
        attributes = payload.get("attributes")
        raw_text = next(
            (
                value
                for value in (
                    payload.get("title"),
                    payload.get("text"),
                    payload.get("caption"),
                )
                if isinstance(value, str)
            ),
            "",
        )
        heading_text = (
            text[int(start) : int(end)]
            if start is not None and end is not None
            else raw_text
        )
        page = row["page_index"]
        if page is None and isinstance(payload.get("page_index"), int):
            page = payload["page_index"]
        item = payload.get("item")
        provenance = item.get("prov") if isinstance(item, dict) else None
        if page is None and isinstance(provenance, list) and provenance:
            page_no = (
                provenance[0].get("page_no")
                if isinstance(provenance[0], dict)
                else None
            )
            page = page_no - 1 if isinstance(page_no, int) else None
        coords = payload.get("coords")
        if not isinstance(coords, str) and isinstance(attributes, dict):
            coords = attributes.get("coords")
        headings.append(
            Heading(
                int(start) if start is not None else None,
                int(end) if end is not None else None,
                int(level) if isinstance(level, int) else None,
                heading_text,
                source,
                int(page) if page is not None else None,
                coords if isinstance(coords, str) else None,
            )
        )
    return tuple(headings)


def pages_for_ranges(
    roles: tuple[RoleRange, ...], ranges: tuple[tuple[int, int], ...]
) -> tuple[int, ...]:
    pages: set[int] = set()
    for start, end in ranges:
        for role in roles:
            if role.start < end and role.end > start:
                pages.update(role.pages)
    return tuple(sorted(pages))


def heading_path_at(headings: tuple[Heading, ...], offset: int) -> tuple[str, ...]:
    ranks = {"docling": 0, "pymupdf4llm": 1, "tei": 2}
    preferred: dict[tuple[int, int], Heading] = {}
    for heading in headings:
        if heading.start is None or heading.end is None or heading.level is None:
            continue
        key = (heading.start, heading.end)
        if key not in preferred or ranks.get(heading.source, 3) < ranks.get(
            preferred[key].source, 3
        ):
            preferred[key] = heading
    stack: list[tuple[int, str]] = []
    for heading in sorted(preferred.values(), key=lambda value: value.start or 0):
        if heading.start > offset:
            break
        while stack and stack[-1][0] >= heading.level:
            stack.pop()
        stack.append((heading.level, heading.text))
    return tuple(value for _, value in stack)


def _read_tables(connection: sqlite3.Connection) -> tuple[TableRecord, ...]:
    tables: list[TableRecord] = []
    for row in connection.execute(
        "SELECT text_start,text_end,page_index,payload FROM structure "
        "WHERE kind='table_serialisation' ORDER BY ordinal"
    ):
        payload = _json_blob(row["payload"], label="table_serialisation")
        serialisation = payload.get("serialisation")
        if not isinstance(serialisation, str):
            raise StoreError("table_serialisation payload has no serialisation text")
        page = payload.get("page_index", row["page_index"])
        tables.append(
            TableRecord(
                row["text_start"],
                row["text_end"],
                serialisation,
                payload.get("caption")
                if isinstance(payload.get("caption"), str)
                else None,
                int(page) if isinstance(page, int) else None,
            )
        )
    return tuple(tables)


def _read_pages(connection: sqlite3.Connection) -> tuple[PageFrame, ...]:
    pages: list[PageFrame] = []
    for row in connection.execute(
        "SELECT page_index,parsed_rotate,parsed_media_box FROM structure "
        "WHERE kind='page_frame' ORDER BY page_index"
    ):
        blob = row["parsed_media_box"]
        if not isinstance(blob, bytes) or len(blob) != 32 or row["page_index"] is None:
            raise StoreError("page_frame has invalid parsed geometry")
        pages.append(
            PageFrame(
                int(row["page_index"]),
                struct.unpack("<4d", blob),
                int(row["parsed_rotate"] or 0),
            )
        )
    return tuple(pages)


def _read_words(connection: sqlite3.Connection) -> tuple[WordRange, ...]:
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tokens'"
    ).fetchone()
    if exists is None:
        return ()
    rows = connection.execute(
        "SELECT encoding,token_count,packed FROM tokens"
    ).fetchmany(2)
    if len(rows) != 1 or rows[0]["encoding"] != "bwt1-le-f64-u32":
        raise StoreError("tokens must contain one bwt1-le-f64-u32 row")
    blob = rows[0]["packed"]
    if not isinstance(blob, bytes) or len(blob) < 8:
        raise StoreError("tokens packed payload is truncated")
    magic, count = struct.unpack_from("<4sI", blob)
    size = struct.calcsize("<I4dII")
    if (
        magic != b"BWT1"
        or count != rows[0]["token_count"]
        or len(blob) != 8 + count * size
    ):
        raise StoreError("tokens packed payload header/count mismatch")
    return tuple(
        WordRange(*struct.unpack_from("<I4dII", blob, 8 + i * size))
        for i in range(count)
    )


def _decode_ranges(
    blob: bytes, *, text_len: int, chunk_id: str
) -> tuple[tuple[int, int], ...]:
    if len(blob) < 4:
        raise StoreError(f"chunk {chunk_id}: truncated text_ranges")
    (count,) = struct.unpack_from("<I", blob)
    expected = 4 + count * 16
    if len(blob) != expected:
        raise StoreError(
            f"chunk {chunk_id}: text_ranges is {len(blob)} bytes, expected {expected}"
        )
    ranges: list[tuple[int, int]] = []
    for index in range(count):
        start, end = struct.unpack_from("<QQ", blob, 4 + index * 16)
        if start > end or end > text_len:
            raise StoreError(f"chunk {chunk_id}: invalid text range [{start}, {end})")
        ranges.append((start, end))
    return tuple(ranges)


def reconstruct_chunk_text(text: str, ranges: tuple[tuple[int, int], ...]) -> str:
    parts: list[str] = []
    for start, end in ranges:
        part = _MARKER_RE.sub("", text[start:end]).strip()
        if part:
            parts.append(part)
    return "\n\n".join(parts)


def _read_vectors(
    connection: sqlite3.Connection,
) -> dict[str, tuple[bytes | None, str | None]]:
    head = connection.execute(
        "SELECT version_id FROM lean_component_heads WHERE stream_id='vectors'"
    ).fetchone()
    if head is None:
        return {}
    version = connection.execute(
        "SELECT payload FROM lean_component_versions "
        "WHERE stream_id='vectors' AND version_id=?",
        (head["version_id"],),
    ).fetchone()
    if version is None:
        raise StoreError("vectors head points to a missing version")
    payload = _json_blob(version["payload"], label="vectors")
    if payload.get("schema") != VECTOR_SCHEMA:
        raise StoreError(f"unsupported legacy vector schema {payload.get('schema')!r}")
    raw_vectors = payload.get("vectors")
    if not isinstance(raw_vectors, list):
        raise StoreError("legacy vector payload has no vectors list")
    vectors: dict[str, tuple[bytes | None, str | None]] = {}
    for raw_vector in raw_vectors:
        if not isinstance(raw_vector, dict) or not isinstance(
            raw_vector.get("chunk_id"), str
        ):
            raise StoreError("invalid vector entry")
        chunk_id = raw_vector["chunk_id"]
        returned_model = raw_vector.get("returned_model")
        model = returned_model if isinstance(returned_model, str) else None
        encoded = raw_vector.get("embedding_base64")
        if not isinstance(encoded, str):
            raise StoreError(f"vector {chunk_id}: missing embedding_base64")
        try:
            decoded = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise StoreError(f"vector {chunk_id}: invalid base64") from exc
        if len(decoded) != VECTOR_DIMS * 4:
            raise StoreError(
                f"vector {chunk_id}: decoded length {len(decoded)}, expected {VECTOR_DIMS * 4}"
            )
        vector = np.frombuffer(decoded, dtype="<f4", count=VECTOR_DIMS)[
            :INDEX_DIMS
        ].copy()
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm == 0.0:
            raise StoreError(
                f"vector {chunk_id}: truncated head has invalid norm {norm}"
            )
        vector /= norm
        embedding = (
            vector.astype("<f4", copy=False).tobytes()
            if model == "text-embedding-3-large"
            else None
        )
        vectors[chunk_id] = (embedding, model)
    return vectors


def _read_bibliography(connection: sqlite3.Connection) -> tuple[BibliographyEntry, ...]:
    entries: list[BibliographyEntry] = []
    rows = connection.execute(
        'SELECT record_id, text_start, text_end, payload FROM "references" '
        "WHERE kind='bibliography_entry' ORDER BY ordinal"
    )
    for row in rows:
        payload = _json_blob(row["payload"], label="bibliography_entry")
        fields = payload.get("fields")
        if not isinstance(fields, dict):
            fields = {}
        authors = fields.get("authors")
        source = payload.get("source")
        dates = fields.get("dates")
        titles = fields.get("titles")
        identifiers = fields.get("identifiers")
        raw_text = fields.get("raw_text")
        first_date = dates[0] if isinstance(dates, list) and dates else None
        year_text = first_date[:4] if isinstance(first_date, str) else ""
        year = int(year_text) if re.fullmatch(r"\d{4}", year_text) else None
        title = titles[0] if isinstance(titles, list) and titles else None
        venue = titles[1] if isinstance(titles, list) and len(titles) > 1 else None
        doi_values = identifiers.get("doi") if isinstance(identifiers, dict) else None
        doi = doi_values[0] if isinstance(doi_values, list) and doi_values else None
        entries.append(
            BibliographyEntry(
                str(row["record_id"]),
                source if isinstance(source, str) else "unknown",
                int(row["text_start"]) if row["text_start"] is not None else None,
                int(row["text_end"]) if row["text_end"] is not None else None,
                json.dumps(authors, ensure_ascii=False)
                if authors is not None
                else None,
                year,
                title if isinstance(title, str) else None,
                venue if isinstance(venue, str) else None,
                doi if isinstance(doi, str) else None,
                raw_text if isinstance(raw_text, str) else None,
                json.dumps(fields, ensure_ascii=False),
            )
        )
    return tuple(entries)


def _read_citations(connection: sqlite3.Connection) -> tuple[CitationMarker, ...]:
    markers: list[CitationMarker] = []
    rows = connection.execute(
        "SELECT record_id, text_start, text_end, bibliography_entry_id, payload "
        "FROM \"references\" WHERE kind='citation_marker' ORDER BY ordinal"
    )
    for row in rows:
        payload = _json_blob(row["payload"], label="citation_marker")
        markers.append(
            CitationMarker(
                str(row["record_id"]),
                int(row["text_start"]) if row["text_start"] is not None else None,
                int(row["text_end"]) if row["text_end"] is not None else None,
                str(row["bibliography_entry_id"])
                if row["bibliography_entry_id"] is not None
                else None,
                payload.get("text") if isinstance(payload.get("text"), str) else None,
                payload.get("target")
                if isinstance(payload.get("target"), str)
                else None,
            )
        )
    return tuple(markers)


def _read_enum_counts(connection: sqlite3.Connection) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for name, column in (
        ("structure_kind", "kind"),
        ("structure_role", "role"),
        ("structure_source", "source"),
    ):
        values: dict[str, int] = {}
        for row in connection.execute(
            f"SELECT {column}, count(*) AS count FROM structure GROUP BY {column}"
        ):
            value = str(row[0]) if row[0] is not None else "null"
            values[value] = int(row[1])
        counts[name] = values
    counts["reference_kind"] = {
        str(row[0]) if row[0] is not None else "null": int(row[1])
        for row in connection.execute(
            'SELECT kind, count(*) AS count FROM "references" GROUP BY kind'
        )
    }
    return counts


def read_paper(location: PaperLocation, *, legacy: bool = True) -> PaperData:
    try:
        with _connect_read_only(location.sqlite_path) as connection:
            receipt_rows = connection.execute(
                "SELECT source_sha256, route, built_at, recipe_version, item_key, "
                "attachment_key FROM receipt"
            ).fetchmany(2)
            if len(receipt_rows) != 1:
                raise StoreError(
                    f"receipt has {len(receipt_rows)} rows; Contract A requires exactly one"
                )
            receipt = receipt_rows[0]
            text_rows = connection.execute("SELECT utf8 FROM text").fetchmany(2)
            if len(text_rows) != 1:
                raise StoreError(
                    f"text has {len(text_rows)} rows; Contract A requires exactly one"
                )
            text_row = text_rows[0]
            utf8 = text_row["utf8"]
            if not isinstance(utf8, bytes):
                raise StoreError("text.utf8 is not a BLOB")
            text = utf8.decode("utf-8")
            roles = _read_roles(connection)
            headings = _read_headings(connection, text)
            tables = _read_tables(connection)
            pages = _read_pages(connection)
            words = _read_words(connection)
            vectors = _read_vectors(connection) if legacy else {}
            chunks: list[LegacyChunk] = []
            rows = (
                connection.execute(
                    "SELECT chunk_id, ordinal, text_start, text_end, text_ranges, payload "
                    "FROM chunks ORDER BY ordinal"
                )
                if legacy
                else ()
            )
            for row in rows:
                chunk_id = str(row["chunk_id"])
                ranges = _decode_ranges(
                    row["text_ranges"], text_len=len(text), chunk_id=chunk_id
                )
                chunk_text = reconstruct_chunk_text(text, ranges)
                payload = _json_blob(row["payload"], label=f"chunk {chunk_id}")
                expected_sha = payload.get("text_sha256")
                actual_sha = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
                if actual_sha != expected_sha:
                    raise StoreError(
                        f"chunk {chunk_id}: text_sha256 mismatch "
                        f"(expected {expected_sha!r}, got {actual_sha})"
                    )
                retrieval_role = payload.get("retrieval_role")
                retrieval_role = (
                    retrieval_role if isinstance(retrieval_role, str) else "unknown"
                )
                node_role = payload.get("node_role")
                node_role = node_role if isinstance(node_role, str) else "unknown"
                scope_label = payload.get("scope_label")
                scope_label = scope_label if isinstance(scope_label, str) else "unknown"
                scope_label_source = payload.get("scope_label_source")
                scope_label_source = (
                    scope_label_source
                    if isinstance(scope_label_source, str)
                    else "unknown"
                )
                label_source = payload.get("label_source")
                label_source = (
                    label_source if isinstance(label_source, str) else "unknown"
                )
                vector = vectors.get(chunk_id, (None, None))
                chunking_version = payload.get("chunking_version")
                chunking_version = (
                    chunking_version if isinstance(chunking_version, str) else "unknown"
                )
                role = (
                    "bibliography"
                    if retrieval_role == "bibliography_reference"
                    else node_role
                )
                chunks.append(
                    LegacyChunk(
                        chunk_id,
                        int(row["ordinal"]),
                        int(row["text_start"]),
                        int(row["text_end"]),
                        chunk_text,
                        role,
                        chunking_version,
                        retrieval_role,
                        node_role,
                        scope_label,
                        scope_label_source,
                        label_source,
                        vector[1],
                        heading_path_at(headings, int(row["text_start"])),
                        pages_for_ranges(roles, ranges),
                        vector[0],
                    )
                )
            bibliography = _read_bibliography(connection)
            citations = _read_citations(connection)
            enum_counts = _read_enum_counts(connection)
    except (OSError, sqlite3.Error, UnicodeDecodeError) as exc:
        raise StoreError(f"{location.doc_id}: cannot read paper.sqlite: {exc}") from exc
    required_strings = ("source_sha256", "route", "built_at", "recipe_version")
    for name in required_strings:
        if not isinstance(receipt[name], str):
            raise StoreError(f"{location.doc_id}: receipt.{name} is not a string")
    return PaperData(
        location.doc_id,
        receipt["item_key"],
        receipt["attachment_key"],
        receipt["source_sha256"],
        receipt["route"],
        receipt["built_at"],
        receipt["recipe_version"],
        text,
        max((page.page for page in pages), default=-1) + 1,
        location.sqlite_bytes,
        location.sqlite_mtime,
        roles,
        headings,
        tables,
        pages,
        words,
        tuple(chunks),
        bibliography,
        citations,
        enum_counts,
    )
