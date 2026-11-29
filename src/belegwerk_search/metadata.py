"""Import optional Zotero metadata into a standalone search index."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import sqlite_vec

_BATCH_SIZE = 500
_ZOTERO_SCHEMA = {
    "items": {"itemID", "key"},
    "itemData": {"itemID", "fieldID", "valueID"},
    "itemDataValues": {"valueID", "value"},
    "fields": {"fieldID", "fieldName"},
    "creators": {"creatorID", "lastName", "firstName"},
    "itemCreators": {"itemID", "creatorID", "orderIndex", "creatorTypeID"},
    "creatorTypes": {"creatorTypeID", "creatorType"},
    "collectionItems": {"collectionID", "itemID"},
    "collections": {"collectionID", "collectionName"},
}


@dataclass(frozen=True)
class MetadataImportReport:
    """Measured result of one Zotero metadata import."""

    documents: int
    documents_with_item_key: int
    matched_items: int
    unmatched_items: int
    updated_documents: int


@dataclass
class _ItemMetadata:
    title: str | None = None
    date: str | None = None
    venue: str | None = None
    doi: str | None = None
    pages: str | None = None
    authors: list[dict[str, str | None]] | None = None
    collections: list[str] | None = None


def _batches(values: Sequence[str]) -> Iterator[Sequence[str]]:
    for offset in range(0, len(values), _BATCH_SIZE):
        yield values[offset : offset + _BATCH_SIZE]


def _placeholders(values: Sequence[object]) -> str:
    return ",".join("?" for _ in values)


def _database_path(index: str | Path) -> Path:
    path = Path(index).expanduser().resolve()
    if path.is_dir():
        path /= "index.sqlite"
    if not path.is_file():
        raise FileNotFoundError(f"index does not exist: {path}")
    return path


def _open_zotero_copy(path: str | Path) -> sqlite3.Connection:
    database = Path(path).expanduser().resolve()
    if not database.is_file():
        raise FileNotFoundError(f"Zotero SQLite copy does not exist: {database}")
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    return connection


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}


def _validate_schemas(
    index: sqlite3.Connection, zotero: sqlite3.Connection
) -> set[str]:
    document_columns = _columns(index, "documents")
    required_documents = {
        "item_key",
        "title",
        "authors_json",
        "year",
        "collections_json",
    }
    missing_documents = required_documents - document_columns
    if missing_documents:
        missing = ", ".join(sorted(missing_documents))
        raise ValueError(f"index documents table is missing columns: {missing}")
    for table, required in _ZOTERO_SCHEMA.items():
        missing = required - _columns(zotero, table)
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"Zotero copy table {table!r} is missing columns: {names}")
    return document_columns


def _load_field_values(
    connection: sqlite3.Connection,
    item_keys: Sequence[str],
    metadata: dict[str, _ItemMetadata],
) -> None:
    attributes = {
        "title": "title",
        "date": "date",
        "publicationtitle": "venue",
        "booktitle": "venue",
        "doi": "doi",
        "pages": "pages",
    }
    for batch in _batches(item_keys):
        rows = connection.execute(
            f"""
            SELECT items.key, fields.fieldName, itemDataValues.value
            FROM items
            JOIN itemData ON itemData.itemID = items.itemID
            JOIN fields ON fields.fieldID = itemData.fieldID
            JOIN itemDataValues ON itemDataValues.valueID = itemData.valueID
            WHERE items.key IN ({_placeholders(batch)})
              AND fields.fieldName IN (
                  'title','date','publicationTitle','bookTitle','DOI','pages'
              )
            ORDER BY items.key,
                     CASE fields.fieldName WHEN 'publicationTitle' THEN 0
                                           WHEN 'bookTitle' THEN 1
                                           ELSE 2 END,
                     fields.fieldID
            """,
            tuple(batch),
        )
        for row in rows:
            item = metadata.setdefault(row["key"], _ItemMetadata())
            attribute = attributes[str(row["fieldName"]).casefold()]
            if getattr(item, attribute) is None:
                setattr(item, attribute, row["value"])


def _load_authors(
    connection: sqlite3.Connection,
    item_keys: Sequence[str],
    metadata: dict[str, _ItemMetadata],
) -> None:
    for batch in _batches(item_keys):
        rows = connection.execute(
            f"""
            SELECT items.key, creators.lastName, creators.firstName,
                   creatorTypes.creatorType AS creatorType
            FROM items
            JOIN itemCreators ON itemCreators.itemID = items.itemID
            JOIN creators ON creators.creatorID = itemCreators.creatorID
            JOIN creatorTypes
              ON creatorTypes.creatorTypeID = itemCreators.creatorTypeID
            WHERE items.key IN ({_placeholders(batch)})
            ORDER BY items.key, itemCreators.orderIndex, creators.creatorID
            """,
            tuple(batch),
        )
        contributors: dict[str, list[tuple[str, dict[str, str]]]] = {}
        for row in rows:
            metadata.setdefault(row["key"], _ItemMetadata())
            contributors.setdefault(row["key"], []).append(
                (
                    str(row["creatorType"]),
                    {"lastName": row["lastName"], "firstName": row["firstName"]},
                )
            )
        for key, rows_for_item in contributors.items():
            # Editors are not chapter co-authors. For an edited volume with no
            # authors, retain its editors as the contributor metadata.
            authored = [name for kind, name in rows_for_item if kind == "author"]
            item = metadata[key]
            item.authors = authored or [name for _, name in rows_for_item]


def _load_collections(
    connection: sqlite3.Connection,
    item_keys: Sequence[str],
    metadata: dict[str, _ItemMetadata],
) -> None:
    for batch in _batches(item_keys):
        rows = connection.execute(
            f"""
            SELECT items.key, collections.collectionName
            FROM items
            JOIN collectionItems ON collectionItems.itemID = items.itemID
            JOIN collections ON collections.collectionID = collectionItems.collectionID
            WHERE items.key IN ({_placeholders(batch)})
            ORDER BY items.key, collections.collectionID
            """,
            tuple(batch),
        )
        for row in rows:
            item = metadata.setdefault(row["key"], _ItemMetadata())
            if item.collections is None:
                item.collections = []
            item.collections.append(row["collectionName"])


def _load_metadata(
    connection: sqlite3.Connection, item_keys: Sequence[str]
) -> dict[str, _ItemMetadata]:
    metadata: dict[str, _ItemMetadata] = {}
    for batch in _batches(item_keys):
        rows = connection.execute(
            f"SELECT key FROM items WHERE key IN ({_placeholders(batch)})",
            tuple(batch),
        )
        for row in rows:
            metadata[row["key"]] = _ItemMetadata()
    _load_field_values(connection, item_keys, metadata)
    _load_authors(connection, item_keys, metadata)
    _load_collections(connection, item_keys, metadata)
    return metadata


def _year(date: str | None) -> int | None:
    prefix = date[:4] if date else ""
    return int(prefix) if len(prefix) == 4 and prefix.isdigit() else None


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _write_metadata(
    connection: sqlite3.Connection,
    metadata: dict[str, _ItemMetadata],
    document_columns: set[str],
) -> int:
    optional = [name for name in ("venue", "doi", "pages") if name in document_columns]
    assignments = [
        "title=?",
        "authors_json=?",
        "year=?",
        "collections_json=?",
        *(f"{name}=?" for name in optional),
    ]
    updates: list[tuple[object, ...]] = []
    for item_key, item in metadata.items():
        values: list[object] = [
            item.title,
            _json(item.authors or []),
            _year(item.date),
            _json(item.collections or []),
        ]
        values.extend(getattr(item, name) for name in optional)
        values.append(item_key)
        updates.append(tuple(values))
    before = connection.total_changes
    connection.executemany(
        f"UPDATE documents SET {', '.join(assignments)} WHERE item_key=?", updates
    )
    return connection.total_changes - before


def import_zotero_metadata(
    index: sqlite3.Connection | str | Path, zotero_sqlite: str | Path
) -> MetadataImportReport:
    """Fill document metadata by matching ``documents.item_key`` to Zotero items.

    ``zotero_sqlite`` is always opened as a read-only SQLite URI. ``index`` may be an
    open connection, an index directory, or the direct path to ``index.sqlite``.
    """

    owns_index = not isinstance(index, sqlite3.Connection)
    index_connection = sqlite3.connect(_database_path(index)) if owns_index else index
    if owns_index:
        index_connection.enable_load_extension(True)
        try:
            sqlite_vec.load(index_connection)
        finally:
            index_connection.enable_load_extension(False)
        index_connection.execute("PRAGMA busy_timeout=60000")
    zotero: sqlite3.Connection | None = None
    try:
        zotero = _open_zotero_copy(zotero_sqlite)
        document_columns = _validate_schemas(index_connection, zotero)
        documents = index_connection.execute(
            "SELECT count(*) FROM documents"
        ).fetchone()[0]
        document_item_keys = [
            row[0]
            for row in index_connection.execute(
                "SELECT item_key FROM documents WHERE item_key IS NOT NULL"
            )
        ]
        item_keys = sorted(set(document_item_keys))
        metadata = _load_metadata(zotero, item_keys)
        matched_documents = sum(key in metadata for key in document_item_keys)
        try:
            index_connection.execute("BEGIN IMMEDIATE")
            updated = _write_metadata(index_connection, metadata, document_columns)
            index_connection.commit()
        except BaseException:
            index_connection.rollback()
            raise
        return MetadataImportReport(
            documents=documents,
            documents_with_item_key=len(document_item_keys),
            matched_items=matched_documents,
            unmatched_items=len(document_item_keys) - matched_documents,
            updated_documents=updated,
        )
    finally:
        if zotero is not None:
            zotero.close()
        if owns_index:
            index_connection.close()
