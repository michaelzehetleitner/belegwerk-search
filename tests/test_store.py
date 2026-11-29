from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest

from belegwerk_search.store import StoreError, iter_papers, open_store, read_paper

from .fixture_store import FixtureStore


def test_reader_reconstructs_legacy_chunks_and_derives_locators(
    fixture_store: FixtureStore,
) -> None:
    store = open_store(fixture_store.root)
    locations = {paper.doc_id: paper for paper in iter_papers(store)}
    assert len(locations) == 6
    paper = read_paper(locations[fixture_store.documents["plain"]])

    assert len(paper.chunks) == 3
    assert paper.chunks[0].text == (
        "evidence synthesis\n\n"
        "Method details span the second page and remain searchable."
    )
    assert paper.chunks[1].text == (
        "Method details span the second page and remain searchable."
    )
    assert "hidden-marker" not in paper.chunks[1].text
    assert "Method details" in paper.chunks[0].text
    assert paper.chunks[0].pages == (0, 1)
    assert paper.chunks[0].heading_path[0].endswith("evidence synthesis")
    assert paper.chunks[2].role == "bibliography"
    assert paper.chunks[0].chunking_version == "contract-v3-paragraph-fusion"
    vector = np.frombuffer(paper.chunks[0].embedding, dtype="<f4")
    assert len(vector) == 1_024
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    assert vector[:2] == pytest.approx([0.6, 0.8])
    assert len(paper.bibliography) == 2
    assert paper.bibliography[0].authors_json == '["Alpha"]'
    assert paper.bibliography[0].source == "grobid-tei"
    assert paper.bibliography[0].year == 2020
    assert paper.bibliography[0].title == "First source"
    assert paper.bibliography[0].venue == "Fixture Journal"
    assert paper.bibliography[0].doi == "10.1000/fixture.1"
    assert paper.bibliography[0].raw_text == "Alpha, A. (2020). First source."
    assert len(paper.citations) == 2
    assert paper.citations[0].bibliography_entry_id == "b1"
    assert len(paper.roles) >= 7
    assert len(paper.headings) == 3


def test_empty_no_heading_no_item_and_no_vector_states_are_readable(
    fixture_store: FixtureStore,
) -> None:
    store = open_store(fixture_store.root)
    locations = {paper.doc_id: paper for paper in iter_papers(store)}
    empty = read_paper(locations[fixture_store.documents["empty_text"]])
    no_headings = read_paper(locations[fixture_store.documents["no_headings"]])
    no_item = read_paper(locations[fixture_store.documents["no_item_key"]])
    no_vectors = read_paper(locations[fixture_store.documents["no_vectors"]])

    assert empty.text == "" and empty.chunks == () and empty.page_count == 3
    assert all(chunk.heading_path == () for chunk in no_headings.chunks)
    assert no_item.item_key is None
    assert all(chunk.embedding is None for chunk in no_vectors.chunks)


def test_unknown_store_schema_is_refused(fixture_store: FixtureStore) -> None:
    manifest_path = fixture_store.root / "store-format.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["schema"] = "belegwerk/lean-paper-store.v999"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(StoreError, match="lean-paper-store.v999"):
        open_store(fixture_store.root)


def test_optional_tokens_table_can_be_absent(fixture_store: FixtureStore) -> None:
    store = open_store(fixture_store.root)
    location = next(
        paper
        for paper in iter_papers(store)
        if paper.doc_id == fixture_store.documents["plain"]
    )
    connection = sqlite3.connect(location.sqlite_path)
    connection.execute("DROP TABLE tokens")
    connection.commit()
    connection.close()

    assert read_paper(location, legacy=False).words == ()


def test_store_manifest_cannot_escape_contract_documents_directory(
    fixture_store: FixtureStore,
) -> None:
    manifest_path = fixture_store.root / "store-format.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["documents"] = "../outside"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(StoreError, match="Contract A requires 'documents'"):
        open_store(fixture_store.root)


def test_unexpected_vector_model_is_data_not_a_paper_failure(
    fixture_store: FixtureStore,
) -> None:
    paper_path = (
        fixture_store.root
        / "documents"
        / fixture_store.documents["plain"]
        / "paper.sqlite"
    )
    connection = sqlite3.connect(paper_path)
    payload = json.loads(
        connection.execute(
            "SELECT payload FROM lean_component_versions WHERE stream_id='vectors'"
        ).fetchone()[0]
    )
    payload["vectors"][0]["returned_model"] = "unexpected-model"
    connection.execute(
        "UPDATE lean_component_versions SET payload=? WHERE stream_id='vectors'",
        (json.dumps(payload),),
    )
    connection.commit()
    connection.close()

    store = open_store(fixture_store.root)
    locations = {paper.doc_id: paper for paper in iter_papers(store)}
    paper = read_paper(locations[fixture_store.documents["plain"]])
    assert paper.chunks[0].vector_model == "unexpected-model"
    assert paper.chunks[0].embedding is None


def test_document_symlinks_are_not_followed(
    fixture_store: FixtureStore, tmp_path
) -> None:
    outside = tmp_path / "outside-paper"
    outside.mkdir()
    (outside / "paper.sqlite").write_bytes(b"not a database")
    (fixture_store.root / "documents" / "zot_symlink").symlink_to(
        outside, target_is_directory=True
    )

    assert len(list(iter_papers(open_store(fixture_store.root)))) == 6


def test_unlisted_chunk_enumerations_are_preserved(fixture_store: FixtureStore) -> None:
    paper_path = (
        fixture_store.root
        / "documents"
        / fixture_store.documents["plain"]
        / "paper.sqlite"
    )
    connection = sqlite3.connect(paper_path)
    row = connection.execute("SELECT rowid, payload FROM chunks LIMIT 1").fetchone()
    payload = json.loads(row[1])
    payload.update(
        {
            "retrieval_role": "future-retrieval-role",
            "node_role": "future-node-role",
            "scope_label": "future-scope",
            "scope_label_source": "future-scope-source",
            "label_source": "future-label-source",
        }
    )
    connection.execute(
        "UPDATE chunks SET payload=? WHERE rowid=?", (json.dumps(payload), row[0])
    )
    connection.commit()
    connection.close()

    store = open_store(fixture_store.root)
    locations = {paper.doc_id: paper for paper in iter_papers(store)}
    chunk = read_paper(locations[fixture_store.documents["plain"]]).chunks[0]
    assert chunk.retrieval_role == "future-retrieval-role"
    assert chunk.node_role == "future-node-role"
    assert chunk.scope_label == "future-scope"
    assert chunk.scope_label_source == "future-scope-source"
    assert chunk.label_source == "future-label-source"


def test_nullable_reference_offsets_are_metadata(fixture_store: FixtureStore) -> None:
    paper_path = (
        fixture_store.root
        / "documents"
        / fixture_store.documents["plain"]
        / "paper.sqlite"
    )
    connection = sqlite3.connect(paper_path)
    connection.execute(
        "UPDATE \"references\" SET text_start=NULL, text_end=NULL WHERE record_id IN ('b2', 'c2')"
    )
    connection.commit()
    connection.close()

    store = open_store(fixture_store.root)
    locations = {paper.doc_id: paper for paper in iter_papers(store)}
    paper = read_paper(locations[fixture_store.documents["plain"]])
    assert paper.bibliography[1].text_start is None
    assert paper.citations[1].text_end is None
