from __future__ import annotations

import os
import random
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from belegwerk_search.index import (
    PROFILE_ID,
    build_index,
    connect_index,
    profile_directory,
)
from belegwerk_search.store import open_store

from .fixture_store import FixtureStore, create_fixture_store
from .test_metadata import _create_zotero_copy


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


def _assert_store_unchanged(root: Path, before: dict[str, tuple[int, int]]) -> None:
    assert _snapshot(root) == before


def test_t7_build_never_writes_store(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    before = _snapshot(fixture_store.root)
    build_index(open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID)
    _assert_store_unchanged(fixture_store.root, before)


def test_t7_mutant_build_that_writes_store_is_rejected(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    before = _snapshot(fixture_store.root)

    def mutant_build() -> None:
        build_index(open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID)
        (fixture_store.root / "MUTANT-WRITE").write_text(
            "this simulates a store-writing build"
        )

    mutant_build()
    with pytest.raises(AssertionError):
        _assert_store_unchanged(fixture_store.root, before)
    print("T7 mutant detected: added store file MUTANT-WRITE")


def test_t8_sigterm_then_rerun_is_complete_and_consistent(tmp_path: Path) -> None:
    fixture = create_fixture_store(tmp_path / "store", extra_plain=24)
    index_root = tmp_path / "indexes"
    command = [
        sys.executable,
        "-m",
        "belegwerk_search.cli",
        "build",
        "--store",
        str(fixture.root),
        "--index",
        str(index_root),
        "--profile",
        PROFILE_ID,
    ]
    environment = os.environ.copy()
    environment["BW_SEARCH_TEST_DELAY_SECONDS"] = "0.08"
    _create_zotero_copy(tmp_path / "zotero-copy.sqlite")
    environment["BW_ZOTERO_SQLITE"] = str(tmp_path / "zotero-copy.sqlite")
    store = open_store(fixture.root)
    index_dir = profile_directory(index_root, store, PROFILE_ID)
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=environment
    )
    target_documents = random.Random(8).randint(3, 18)
    deadline = time.monotonic() + 10
    partial_documents = 0
    while time.monotonic() < deadline and partial_documents < target_documents:
        if process.poll() is not None:
            break
        try:
            probe = sqlite3.connect(
                f"file:{index_dir / 'index.sqlite'}?mode=ro", uri=True
            )
            try:
                partial_documents = probe.execute(
                    "SELECT count(*) FROM documents"
                ).fetchone()[0]
            finally:
                probe.close()
        except sqlite3.OperationalError:
            pass
        time.sleep(0.02)
    assert partial_documents >= target_documents
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=10)
    assert process.returncode == 143

    interrupted = connect_index(index_dir)
    try:
        partial_documents = interrupted.execute(
            "SELECT count(*) FROM documents"
        ).fetchone()[0]
    finally:
        interrupted.close()
    assert 0 < partial_documents < 30

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=environment,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    connection = sqlite3.connect(index_dir / "index.sqlite")
    try:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        documents = connection.execute("SELECT count(*) FROM documents").fetchone()[0]
        chunks = connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
        unique_chunks = connection.execute(
            "SELECT count(*) FROM (SELECT doc_id, chunk_id FROM chunks GROUP BY doc_id, chunk_id)"
        ).fetchone()[0]
    finally:
        connection.close()
    assert documents == 30
    assert chunks == unique_chunks
