from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

import belegwerk_search.index as index_module
from belegwerk_search.index import (
    PROFILE_ID,
    V4_INT8_PROFILE_ID,
    build_index,
    connect_index,
    profile_directory,
    remove_from_index,
    requantize_index,
    status_data,
)
from belegwerk_search.store import open_store

from .fixture_store import FixtureStore, create_fixture_store


def test_requantize_fixture_profile_preserves_content_and_quantizes_vectors(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    source, _ = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID
    )
    destination = tmp_path / V4_INT8_PROFILE_ID
    report = requantize_index(source, destination)
    assert report.operation == "requantize"
    assert report.chunks_written > 0
    assert report.vectors_written > 0
    assert report.spend_eur == 0.0
    profile = json.loads((destination / "profile.json").read_text())
    assert profile["profile_id"] == V4_INT8_PROFILE_ID
    assert profile["profile"]["vector_dtype"] == "int8"

    source_connection = connect_index(source, read_only=True)
    target_connection = connect_index(destination, read_only=True)
    try:
        for table in ("documents", "chunks", "bibliography", "page_ranges"):
            assert (
                source_connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                == target_connection.execute(
                    f"SELECT count(*) FROM {table}"
                ).fetchone()[0]
            )
        vector = target_connection.execute(
            "SELECT embedding FROM vectors LIMIT 1"
        ).fetchone()[0]
        assert len(vector) == 1024
    finally:
        source_connection.close()
        target_connection.close()


def test_int8_vector_rejects_unquantized_float_query(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    source, _ = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID
    )
    destination = tmp_path / V4_INT8_PROFILE_ID
    requantize_index(source, destination)
    connection = connect_index(destination, read_only=True)
    try:
        float_query = b"\0" * (1024 * 4)
        with pytest.raises(sqlite3.OperationalError):
            connection.execute(
                "SELECT chunk_rowid FROM vectors WHERE embedding MATCH ? AND k=1",
                (float_query,),
            ).fetchall()
    finally:
        connection.close()


def test_build_is_incremental_and_status_has_contract_counts(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    store = open_store(fixture_store.root)
    index_dir, first = build_index(store, tmp_path / "indexes", PROFILE_ID)
    _, second = build_index(store, tmp_path / "indexes", PROFILE_ID)
    status = status_data(index_dir)

    assert first.papers_indexed == 6
    assert first.papers_failed == 0
    assert first.spend_eur == 0
    assert second.papers_attempted == 0
    assert second.papers_skipped == 6
    assert status["documents"] == {
        "empty_text": 1,
        "failed": 0,
        "indexed": 4,
        "lexical_only": 1,
    }
    assert status["chunks"] == 15
    assert status["vectors"] == 8
    assert status["retrieval_roles"] == {
        "bibliography_reference": 5,
        "retrievable": 10,
    }
    assert status["chunking_versions"] == {"contract-v3-paragraph-fusion": 15}
    assert status["bibliography_sources"] == {"grobid-tei": 10}
    assert status["document_routes"] == {"native": 5, "ocr": 1}
    assert status["recipe_versions"] == {"v5-attested-compound-hyphens": 6}
    assert status["vector_models"] == {"text-embedding-3-large": 8}
    assert status["bytes"] > 0
    assert status["last_build"]["index_bytes"] == status["bytes"]
    connection = sqlite3.connect(index_dir / "index.sqlite")
    meta_keys = {
        row[0]
        for row in connection.execute(
            "SELECT key FROM meta WHERE key LIKE '%count' OR key='document_states'"
        )
    }
    bibliography = connection.execute(
        "SELECT year, title, venue, doi, raw_text FROM bibliography "
        "WHERE doc_id=? AND entry_id='b1'",
        (fixture_store.documents["plain"],),
    ).fetchone()
    page_ranges = connection.execute(
        "SELECT count(*) FROM page_ranges WHERE doc_id=?",
        (fixture_store.documents["plain"],),
    ).fetchone()[0]
    connection.close()
    assert meta_keys == {
        "documents_count",
        "chunks_count",
        "vectors_count",
        "document_states",
    }
    assert bibliography == (
        2020,
        "First source",
        "Fixture Journal",
        "10.1000/fixture.1",
        "Alpha, A. (2020). First source.",
    )
    assert page_ranges > 0


def test_remove_then_forced_add_are_idempotent_and_fast(
    fixture_store: FixtureStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = open_store(fixture_store.root)
    root = tmp_path / "indexes"
    index_dir, _ = build_index(store, root, PROFILE_ID)
    doc_id = fixture_store.documents["plain"]
    started = time.monotonic()
    removed = remove_from_index(index_dir, doc_id)
    assert removed.papers_removed == 1
    monkeypatch.setattr(
        index_module,
        "iter_papers",
        lambda _store: (_ for _ in ()).throw(AssertionError("add walked full store")),
    )
    _, added = build_index(
        store,
        root,
        PROFILE_ID,
        force_doc_ids={doc_id},
        only_doc_ids={doc_id},
        operation="add",
    )
    assert time.monotonic() - started < 5
    assert added.papers_indexed == 1
    assert status_data(index_dir)["documents"]["indexed"] == 4


def test_prune_removes_documents_absent_from_store(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    store = open_store(fixture_store.root)
    root = tmp_path / "indexes"
    index_dir, _ = build_index(store, root, PROFILE_ID)
    connection = sqlite3.connect(index_dir / "index.sqlite")
    connection.execute(
        "INSERT INTO documents SELECT 'zot_absent', item_key, attachment_key, "
        "source_sha256, route, built_at, recipe_version, text_len, page_count, "
        "paper_sqlite_bytes, "
        "paper_sqlite_mtime, state, error, title, authors_json, year, collections_json, "
        "venue, doi, pages, indexed_at, text, enum_counts_json, reader_version "
        "FROM documents LIMIT 1"
    )
    connection.commit()
    connection.close()
    _, report = build_index(store, root, PROFILE_ID, prune=True)
    assert report.papers_removed == 1


def test_profile_that_requires_embedding_is_refused_without_creating_index(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="embedding spend"):
        build_index(
            open_store(fixture_store.root), tmp_path / "indexes", "new-embed-profile"
        )
    assert not (tmp_path / "indexes").exists()


def test_d1_bibliography_schema_migrates_and_query_connection_is_read_only(
    tmp_path: Path,
) -> None:
    index_dir = tmp_path / "profile"
    index_dir.mkdir()
    connection = sqlite3.connect(index_dir / "index.sqlite")
    connection.execute(
        "CREATE TABLE bibliography("
        "doc_id TEXT NOT NULL, entry_id TEXT NOT NULL, text_start INTEGER NOT NULL, "
        "text_end INTEGER NOT NULL, authors_json TEXT, year INTEGER, title TEXT, "
        "raw_text TEXT, PRIMARY KEY(doc_id, entry_id))"
    )
    connection.commit()
    connection.close()

    migrated = connect_index(index_dir, create=True)
    columns = {
        row[1]: row for row in migrated.execute("PRAGMA table_info(bibliography)")
    }
    migrated.close()
    assert {"venue", "doi", "fields_json", "source"} <= columns.keys()
    assert columns["text_start"][3] == 0
    assert columns["text_end"][3] == 0
    assert columns["source"][3] == 1

    migrated_read = connect_index(index_dir)
    document_columns = {
        row[1] for row in migrated_read.execute("PRAGMA table_info(documents)")
    }
    migrated_read.close()
    assert "page_count" in document_columns

    read_only = connect_index(index_dir, read_only=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        read_only.execute("INSERT INTO meta VALUES('forbidden', 'write')")
    read_only.close()


def test_reindex_preserves_imported_metadata(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    store = open_store(fixture_store.root)
    root = tmp_path / "indexes"
    doc_id = fixture_store.documents["plain"]
    index_dir, _ = build_index(store, root, PROFILE_ID)
    connection = sqlite3.connect(index_dir / "index.sqlite")
    connection.execute(
        "UPDATE documents SET title='Preserved',authors_json='[]',year=2026,"
        "collections_json='[]',venue='Venue',doi='10.1/test' WHERE doc_id=?",
        (doc_id,),
    )
    connection.commit()
    connection.close()

    build_index(
        store,
        root,
        PROFILE_ID,
        force_doc_ids={doc_id},
        only_doc_ids={doc_id},
        operation="add",
    )
    connection = sqlite3.connect(index_dir / "index.sqlite")
    metadata = connection.execute(
        "SELECT title,authors_json,year,collections_json,venue,doi "
        "FROM documents WHERE doc_id=?",
        (doc_id,),
    ).fetchone()
    connection.close()
    assert metadata == ("Preserved", "[]", 2026, "[]", "Venue", "10.1/test")


def test_duplicate_page_ranges_merge_page_provenance(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    doc_id = fixture_store.documents["plain"]
    paper = fixture_store.root / "documents" / doc_id / "paper.sqlite"
    connection = sqlite3.connect(paper)
    start, end, raw_payload = connection.execute(
        "SELECT text_start,text_end,payload FROM structure "
        "WHERE kind='role' AND source='docling' ORDER BY ordinal LIMIT 1"
    ).fetchone()
    payload = json.loads(raw_payload)
    payload["item"]["prov"][0]["page_no"] = 2
    connection.execute(
        "INSERT INTO structure(ordinal,record_id,kind,text_start,text_end,role,source,payload) "
        "VALUES(99999,'duplicate-role','role',?,?,?,?,?)",
        (start, end, "title", "docling", json.dumps(payload)),
    )
    connection.commit()
    connection.close()

    index_dir, report = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID
    )
    assert report.papers_failed == 0
    connection = sqlite3.connect(index_dir / "index.sqlite")
    pages = connection.execute(
        "SELECT pages_json FROM page_ranges "
        "WHERE doc_id=? AND text_start=? AND text_end=?",
        (doc_id, start, end),
    ).fetchone()[0]
    connection.close()
    assert json.loads(pages) == [0, 1]


def test_t6_progress_at_100_and_failed_paper_is_a_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = create_fixture_store(tmp_path / "store", extra_plain=95)
    corrupt = fixture.root / "documents" / fixture.documents["plain"] / "paper.sqlite"
    connection = sqlite3.connect(corrupt)
    payload = json.loads(
        connection.execute("SELECT payload FROM chunks LIMIT 1").fetchone()[0]
    )
    payload["text_sha256"] = "0" * 64
    connection.execute(
        "UPDATE chunks SET payload=? WHERE ordinal=0", (json.dumps(payload),)
    )
    connection.commit()
    connection.close()

    index_dir, report = build_index(
        open_store(fixture.root), tmp_path / "indexes", PROFILE_ID
    )
    output = capsys.readouterr().out
    assert "done=100/101" in output and "ETA=" in output
    assert report.papers_failed == 1
    connection = sqlite3.connect(index_dir / "index.sqlite")
    state, error = connection.execute(
        "SELECT state, error FROM documents WHERE doc_id=?",
        (fixture.documents["plain"],),
    ).fetchone()
    connection.close()
    assert state == "failed"
    assert "text_sha256 mismatch" in error


def test_t6_heartbeat_runs_while_a_single_paper_is_slow(
    fixture_store: FixtureStore,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BW_SEARCH_TEST_DELAY_SECONDS", "0.12")
    monkeypatch.setenv("BW_SEARCH_PROGRESS_INTERVAL_SECONDS", "0.04")
    build_index(open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID)
    progress = [
        line
        for line in capsys.readouterr().out.splitlines()
        if "progress done=" in line
    ]
    assert len(progress) > 7
    assert sum("done=0/6" in line for line in progress) >= 2


def test_scan_failure_becomes_failed_document_row(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    broken = (
        fixture_store.root
        / "documents"
        / fixture_store.documents["plain"]
        / "paper.sqlite"
    )
    connection = sqlite3.connect(broken)
    connection.execute("DROP TABLE receipt")
    connection.commit()
    connection.close()

    index_dir, report = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID
    )
    assert report.papers_failed == 1
    connection = sqlite3.connect(index_dir / "index.sqlite")
    state = connection.execute(
        "SELECT state FROM documents WHERE doc_id=?",
        (fixture_store.documents["plain"],),
    ).fetchone()[0]
    connection.close()
    assert state == "failed"


def test_profile_directory_matches_contract_layout(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    store = open_store(fixture_store.root)
    assert profile_directory(tmp_path, store, PROFILE_ID) == (
        tmp_path.resolve() / "synthetic-contract-a" / PROFILE_ID
    )


def test_build_accepts_an_existing_profile_directory_without_nesting(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    store = open_store(fixture_store.root)
    index_dir, _ = build_index(store, tmp_path / "indexes", PROFILE_ID)

    returned, report = build_index(store, index_dir, PROFILE_ID)

    assert returned == index_dir
    assert report.papers_attempted == 0
    assert report.papers_skipped == 6
    assert not (index_dir / store.store_instance_id).exists()


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("profile_id", "legacy-v3__wrong"),
        ("store_root", "/wrong/store"),
        ("store_instance_id", "wrong-instance"),
        ("store_schema", "belegwerk/lean-paper-store.wrong"),
    ],
)
def test_existing_profile_directory_metadata_must_match(
    fixture_store: FixtureStore,
    tmp_path: Path,
    key: str,
    bad_value: str,
) -> None:
    store = open_store(fixture_store.root)
    index_dir, _ = build_index(store, tmp_path / "indexes", PROFILE_ID)
    profile_path = index_dir / "profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    profile[key] = bad_value
    profile_path.write_text(json.dumps(profile), encoding="utf-8")

    with pytest.raises(ValueError, match=rf"existing profile {key} mismatch"):
        build_index(store, index_dir, PROFILE_ID)

    assert not (index_dir / store.store_instance_id).exists()
