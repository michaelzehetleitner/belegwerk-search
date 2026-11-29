"""The cut's domain (Contract C amendment 2026-10-11, profile `domain.variant`).

Research must stay exactly what it was: the same profile directory names, chunk ids,
chunk rows and reader version as the code before the amendment produced. Legal is a
cut of its own and never shares a directory with research.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from belegwerk_cutter import CUTTER_ID, CutConfig, cut

from belegwerk_search.build.cut_adapter import chunk_text, to_cut_input
from belegwerk_search.cli import run
from belegwerk_search.index import (
    PROFILES,
    V4_INT8_PROFILE_ID,
    V4_PROFILE_ID,
    V4_READER_VERSION,
    build_index,
    connect_index,
    resolve_profile,
)
from belegwerk_search.store import INDEX_DIMS, iter_papers, open_store, read_paper

from .fixture_store import FixtureStore
from .test_user_profile import STORE_ID, _library_profile, _write_profile

_CHUNK_ROWS = (
    "SELECT doc_id, ordinal, chunk_id, chunking_version, text, ranges_json, "
    "flags_json FROM chunks ORDER BY doc_id, ordinal"
)


def _chunk_rows(index_dir: Path) -> tuple[list[tuple], set[str]]:
    connection = connect_index(index_dir, read_only=True)
    try:
        rows = [tuple(row) for row in connection.execute(_CHUNK_ROWS)]
        readers = {
            row[0] for row in connection.execute("SELECT reader_version FROM documents")
        }
    finally:
        connection.close()
    return rows, readers


def test_research_cut_is_identical_to_before_the_amendment(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    # Profile ids as the code wrote them before: from CUTTER_ID alone.
    assert V4_PROFILE_ID == f"v4-{CUTTER_ID}__te3l-1024-f32"
    assert V4_INT8_PROFILE_ID == f"v4-{CUTTER_ID}__te3l-1024-i8"
    assert resolve_profile("v4") == resolve_profile("v4", "research") == V4_PROFILE_ID
    before = {
        "cutter": CUTTER_ID,
        "embed_model": "text-embedding-3-large",
        "dims_stored": INDEX_DIMS,
        "vector_dtype": "float32",
    }
    assert PROFILES[V4_PROFILE_ID] == before
    assert PROFILES[V4_INT8_PROFILE_ID] == {**before, "vector_dtype": "int8"}

    store = open_store(fixture_store.root)
    index_dir, report = build_index(store, tmp_path, "v4", no_embed=True)
    assert index_dir.name == V4_PROFILE_ID and report.papers_failed == 0
    rows, readers = _chunk_rows(index_dir)
    assert readers == {f"{V4_READER_VERSION}+{CUTTER_ID}"}

    # Every chunk row recomputed the old way: cut() without a config, and the
    # chunk-id formula with CUTTER_ID.
    expected = []
    for location in iter_papers(store):
        paper = read_paper(location, legacy=False)
        result = cut(to_cut_input(paper, location.directory / "source.pdf"))
        for ordinal, chunk in enumerate(result.chunks):
            inner = hashlib.sha256((chunk.text or "").encode()).hexdigest()
            raw = f"{CUTTER_ID}|{paper.doc_id}|{ordinal}|{chunk.ranges}|{inner}"
            expected.append(
                (
                    paper.doc_id,
                    ordinal,
                    hashlib.sha256(raw.encode()).hexdigest(),
                    CUTTER_ID,
                    chunk_text(paper, chunk),
                    json.dumps(chunk.ranges),
                    json.dumps(chunk.flags),
                )
            )
    assert rows and rows == sorted(expected)


def test_legal_profile_cuts_into_its_own_directory(
    fixture_store: FixtureStore, isolated_data_folder: Path, tmp_path: Path, capsys
) -> None:
    legal = CutConfig(domain="legal").cutter_id
    assert legal.startswith(f"{CUTTER_ID}+legal") and legal != CUTTER_ID
    assert resolve_profile("v4", "legal") == f"v4-{legal}__te3l-1024-f32"
    _write_profile(
        isolated_data_folder,
        _library_profile(fixture_store, 'metadata_source = "none"\n')
        + '[domain]\nvariant = "legal"\n',
    )
    assert run(["build", "--profile", "v4"]) == 0
    built = isolated_data_folder / "indexes" / STORE_ID
    assert [path.name for path in built.iterdir()] == [f"v4-{legal}__te3l-1024-f32"]
    index_dir = built / f"v4-{legal}__te3l-1024-f32"
    profile = json.loads((index_dir / "profile.json").read_text(encoding="utf-8"))
    assert profile["profile"]["cutter"] == legal
    rows, readers = _chunk_rows(index_dir)
    assert rows and {row[3] for row in rows} == {legal}
    assert readers == {f"{V4_READER_VERSION}+{legal}"}

    research_dir, _ = build_index(
        open_store(fixture_store.root), tmp_path, "v4", no_embed=True
    )
    research_ids = {row[2] for row in _chunk_rows(research_dir)[0]}
    assert research_ids.isdisjoint(row[2] for row in rows)

    capsys.readouterr()
    doc_id = fixture_store.documents["plain"]
    assert run(["cut-preview", "--doc", doc_id, "--cutter", "v4", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["receipt"]["cutter_id"] == legal
