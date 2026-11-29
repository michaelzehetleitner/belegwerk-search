"""Profiles, connections and the index schema — everything about the file's shape."""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import sqlite_vec
from belegwerk_cutter import CutConfig

from .ollama import MODEL as OLLAMA_MODEL
from .ollama import QUERY_INSTRUCTION
from .query import lexical_fold
from .store import INDEX_DIMS, StoreInfo

PROFILE_ID = "legacy-v3__te3l-1024-f32"
PROFILES: dict[str, dict[str, object]] = {
    PROFILE_ID: {
        "cutter": "legacy-v3@contract-v3-paragraph-fusion",
        "embed_model": "text-embedding-3-large",
        "dims_stored": INDEX_DIMS,
        "vector_dtype": "float32",
    }
}
CUT_CONFIGS: dict[str, CutConfig] = {}  # v4 profile id -> the cut it holds (Contract C)
for _cut in (CutConfig(), CutConfig(domain="legal")):  # research first, ids unchanged
    for _short, _dtype in (("f32", "float32"), ("i8", "int8")):
        _id = f"v4-{_cut.cutter_id}__te3l-1024-{_short}"
        CUT_CONFIGS[_id] = _cut
        PROFILES[_id] = {**PROFILES[PROFILE_ID], "cutter": _cut.cutter_id}
        PROFILES[_id]["vector_dtype"] = _dtype
for _cut in (CutConfig(), CutConfig(domain="legal")):
    _id = f"v4-{_cut.cutter_id}__qwen3e-06b-1024-f32"
    CUT_CONFIGS[_id] = _cut
    PROFILES[_id] = {
        "cutter": _cut.cutter_id,
        "embed_model": OLLAMA_MODEL,
        "dims_stored": INDEX_DIMS,
        "vector_dtype": "float32",
        "embed_provider": "ollama",
        "query_instruction": QUERY_INSTRUCTION,
    }
V4_PROFILE_ID, V4_INT8_PROFILE_ID = list(CUT_CONFIGS)[:2]
INDEX_SCHEMA_VERSION = "5"
LEXICAL_FOLD = "nfkc"  # meta value: chunks_fts holds lexical_fold(text), see query.py
READER_VERSION = "contract-a@5795e4e+d4b-partition"
V4_READER_VERSION = f"{READER_VERSION}+chunk-id@4d54bc1+table-sweep@079bbd2"


def resolve_profile(
    profile_id: str, domain: str = "research", embedding_provider: str = "openai"
) -> str:
    """The alias "v4" names the cut of `domain` (the profile's `domain.variant`)."""
    suffix = (
        "qwen3e-06b-1024-f32" if embedding_provider == "ollama" else "te3l-1024-f32"
    )
    v4 = f"v4-{CutConfig(domain=domain).cutter_id}__{suffix}"
    resolved = v4 if profile_id == "v4" else profile_id
    if resolved not in PROFILES:
        raise ValueError(
            f"profile {profile_id!r} is unavailable because it may require embedding spend; "
            f"choose {PROFILE_ID!r} or 'v4' with --no-embed/--embed"
        )
    return resolved


def _reader_version(profile_id: str) -> str:
    return (
        READER_VERSION
        if profile_id == PROFILE_ID
        else f"{V4_READER_VERSION}+{CUT_CONFIGS[profile_id].cutter_id}"
    )


def profile_directory(
    index_root: str | Path, store: StoreInfo, profile_id: str
) -> Path:
    profile_id = resolve_profile(profile_id)
    return (
        Path(index_root).expanduser().resolve() / store.store_instance_id / profile_id
    )


def _validate_existing_profile(
    index_dir: Path, store: StoreInfo, profile_id: str
) -> None:
    profile_path = index_dir / "profile.json"
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"cannot validate existing profile directory {index_dir}: {exc}"
        ) from exc
    expected = {
        "profile_id": profile_id,
        "store_root": str(store.root),
        "store_instance_id": store.store_instance_id,
        "store_schema": store.schema,
    }
    for key, value in expected.items():
        if profile.get(key) != value:
            raise ValueError(
                f"existing profile {key} mismatch: expected {value!r}, "
                f"found {profile.get(key)!r}"
            )


def _build_directory(index_root: str | Path, store: StoreInfo, profile_id: str) -> Path:
    supplied = Path(index_root).expanduser().resolve()
    if (supplied / "index.sqlite").is_file():
        _validate_existing_profile(supplied, store, profile_id)
        return supplied
    return profile_directory(supplied, store, profile_id)


def _directory_bytes(directory: Path) -> int:
    return sum(path.stat().st_size for path in directory.iterdir() if path.is_file())


def _load_extension(connection: sqlite3.Connection) -> None:
    connection.enable_load_extension(True)
    try:
        sqlite_vec.load(connection)
    finally:
        connection.enable_load_extension(False)


def connect_index(
    index_dir: str | Path,
    *,
    create: bool = False,
    read_only: bool = False,
    profile_id: str = PROFILE_ID,
) -> sqlite3.Connection:
    directory = Path(index_dir)
    database = directory / "index.sqlite"
    if create and read_only:
        raise ValueError("an index connection cannot be both created and read-only")
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    elif not database.is_file():
        raise FileNotFoundError(f"index does not exist: {database}")
    if read_only:
        connection = sqlite3.connect(
            f"file:{database.resolve()}?mode=ro", uri=True, timeout=60.0
        )
    else:
        connection = sqlite3.connect(database, timeout=60.0)
    connection.row_factory = sqlite3.Row
    connection.create_function("lexical_fold", 1, lexical_fold, deterministic=True)
    _load_extension(connection)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=60000")
    if read_only:
        connection.execute("PRAGMA query_only=ON")
    if create:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        _create_schema(connection, resolve_profile(profile_id))
    return connection


def _create_schema(connection: sqlite3.Connection, profile_id: str) -> None:
    vector_type = "int8" if PROFILES[profile_id]["vector_dtype"] == "int8" else "float"
    connection.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS documents(
            doc_id TEXT PRIMARY KEY,
            item_key TEXT,
            attachment_key TEXT,
            source_sha256 TEXT,
            route TEXT,
            built_at TEXT,
            recipe_version TEXT,
            text_len INTEGER NOT NULL,
            page_count INTEGER NOT NULL DEFAULT 0,
            paper_sqlite_bytes INTEGER NOT NULL,
            paper_sqlite_mtime INTEGER NOT NULL,
            state TEXT NOT NULL CHECK(state IN ('indexed','lexical_only','empty_text','failed')),
            error TEXT,
            title TEXT,
            authors_json TEXT,
            year INTEGER,
            collections_json TEXT,
            venue TEXT,
            doi TEXT,
            pages TEXT,
            indexed_at TEXT NOT NULL,
            text BLOB NOT NULL,
            enum_counts_json TEXT NOT NULL DEFAULT '{{}}',
            reader_version TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS chunks(
            rowid INTEGER PRIMARY KEY,
            doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
            chunk_id TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            text_start INTEGER NOT NULL,
            text_end INTEGER NOT NULL,
            text TEXT NOT NULL,
            role TEXT NOT NULL,
            chunking_version TEXT NOT NULL,
            retrieval_role TEXT NOT NULL,
            node_role TEXT NOT NULL,
            scope_label TEXT NOT NULL,
            scope_label_source TEXT NOT NULL,
            label_source TEXT NOT NULL,
            vector_model TEXT,
            heading_path_json TEXT NOT NULL,
            pages_json TEXT NOT NULL,
            ranges_json TEXT NOT NULL DEFAULT '[]',
            flags_json TEXT NOT NULL DEFAULT '[]',
            UNIQUE(doc_id, chunk_id)
        );
        CREATE INDEX IF NOT EXISTS chunks_doc_id ON chunks(doc_id);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            text,
            content='chunks',
            content_rowid='rowid',
            tokenize='unicode61 remove_diacritics 2'
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS vectors USING vec0(
            chunk_rowid INTEGER PRIMARY KEY,
            embedding {vector_type}[{INDEX_DIMS}]
        );
        CREATE TABLE IF NOT EXISTS bibliography(
            doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
            entry_id TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'unknown',
            text_start INTEGER,
            text_end INTEGER,
            authors_json TEXT,
            year INTEGER,
            title TEXT,
            venue TEXT,
            doi TEXT,
            raw_text TEXT,
            fields_json TEXT NOT NULL DEFAULT '{{}}',
            PRIMARY KEY(doc_id, entry_id)
        );
        CREATE TABLE IF NOT EXISTS page_ranges(
            doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
            text_start INTEGER NOT NULL,
            text_end INTEGER NOT NULL,
            pages_json TEXT NOT NULL,
            PRIMARY KEY(doc_id, text_start, text_end)
        );
        CREATE INDEX IF NOT EXISTS page_ranges_doc_range
            ON page_ranges(doc_id, text_start, text_end);
        CREATE TABLE IF NOT EXISTS meta(
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """
    )
    _ensure_column(
        connection, "documents", "enum_counts_json", "TEXT NOT NULL DEFAULT '{}'"
    )
    _ensure_column(connection, "documents", "page_count", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(connection, "documents", "venue", "TEXT")
    _ensure_column(connection, "documents", "doi", "TEXT")
    _ensure_column(connection, "documents", "pages", "TEXT")
    _ensure_column(
        connection, "documents", "reader_version", "TEXT NOT NULL DEFAULT ''"
    )
    _ensure_column(
        connection, "chunks", "retrieval_role", "TEXT NOT NULL DEFAULT 'unknown'"
    )
    _ensure_column(
        connection, "chunks", "chunking_version", "TEXT NOT NULL DEFAULT 'unknown'"
    )
    _ensure_column(connection, "chunks", "node_role", "TEXT NOT NULL DEFAULT 'unknown'")
    _ensure_column(
        connection, "chunks", "scope_label", "TEXT NOT NULL DEFAULT 'unknown'"
    )
    _ensure_column(
        connection, "chunks", "scope_label_source", "TEXT NOT NULL DEFAULT 'unknown'"
    )
    _ensure_column(
        connection, "chunks", "label_source", "TEXT NOT NULL DEFAULT 'unknown'"
    )
    _ensure_column(connection, "chunks", "vector_model", "TEXT")
    _ensure_column(connection, "chunks", "ranges_json", "TEXT NOT NULL DEFAULT '[]'")
    _ensure_column(connection, "chunks", "flags_json", "TEXT NOT NULL DEFAULT '[]'")
    _migrate_bibliography(connection)
    connection.executemany(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (("index_schema", INDEX_SCHEMA_VERSION), ("profile_id", profile_id)),
    )
    connection.commit()
    _fold_lexical_index(connection)


_FOLDED_TRIGGERS = """
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, lexical_fold(new.text));
END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text)
    VALUES('delete', old.rowid, lexical_fold(old.text));
END;
CREATE TRIGGER chunks_au AFTER UPDATE OF text ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text)
    VALUES('delete', old.rowid, lexical_fold(old.text));
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, lexical_fold(new.text));
END;"""  # the word index receives chunk text through lexical_fold (query.py)


def _fold_lexical_index(connection: sqlite3.Connection, batch: int = 20_000) -> None:
    """Install the folding triggers; refill a word index built before the fold once."""
    meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
    if meta.get("lexical_fold") == LEXICAL_FOLD:
        return
    started = shown = time.monotonic()
    top = connection.execute("SELECT coalesce(max(rowid), 0) FROM chunks").fetchone()[0]
    connection.execute("BEGIN IMMEDIATE")
    for name in ("chunks_ai", "chunks_ad", "chunks_au"):
        connection.execute(f"DROP TRIGGER IF EXISTS {name}")
    for statement in _FOLDED_TRIGGERS.split("END;")[:-1]:
        connection.execute(statement + "END")
    connection.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('delete-all')")
    for low in range(0, top, batch):
        connection.execute(
            "INSERT INTO chunks_fts(rowid, text) SELECT rowid, lexical_fold(text) "
            "FROM chunks WHERE rowid > ? AND rowid <= ?",
            (low, low + batch),
        )
        if (now := time.monotonic()) - shown >= 30:
            done = min(low + batch, top) / top
            eta = (now - started) * (1 - done) / done
            print(f"word index fold: {done:.0%} ETA {eta:.0f}s", file=sys.stderr)
            shown = now
    connection.execute(
        "INSERT INTO meta(key, value) VALUES('lexical_fold', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (LEXICAL_FOLD,),
    )
    connection.commit()
    if top:
        rows = connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
        seconds = time.monotonic() - started
        print(f"word index fold: {rows} chunks in {seconds:.1f}s", file=sys.stderr)


def _ensure_column(
    connection: sqlite3.Connection, table: str, column: str, declaration: str
) -> None:
    columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    if column not in columns:
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")


def _migrate_bibliography(connection: sqlite3.Connection) -> None:
    columns = {
        row[1]: row for row in connection.execute("PRAGMA table_info(bibliography)")
    }
    if (
        {
            "venue",
            "doi",
            "fields_json",
            "source",
        }.issubset(columns)
        and not columns["text_start"][3]
        and columns["source"][3]
    ):
        return
    connection.execute("ALTER TABLE bibliography RENAME TO bibliography_d1")
    connection.execute(
        """
        CREATE TABLE bibliography(
            doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
            entry_id TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'unknown',
            text_start INTEGER,
            text_end INTEGER,
            authors_json TEXT,
            year INTEGER,
            title TEXT,
            venue TEXT,
            doi TEXT,
            raw_text TEXT,
            fields_json TEXT NOT NULL DEFAULT '{}',
            PRIMARY KEY(doc_id, entry_id)
        )
        """
    )
    source_expression = (
        "COALESCE(source,'unknown')" if "source" in columns else "'unknown'"
    )
    connection.execute(
        f"""
        INSERT INTO bibliography(
            doc_id, entry_id, source, text_start, text_end, authors_json, year, title,
            raw_text
        )
        SELECT doc_id, entry_id, {source_expression}, text_start, text_end, authors_json,
               year, title, raw_text
        FROM bibliography_d1
        """
    )
    connection.execute("DROP TABLE bibliography_d1")
