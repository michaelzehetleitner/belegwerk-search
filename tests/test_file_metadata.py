"""`library.metadata_source = "files"` (Contract F.3) over invented receipts.

The receipt columns `source_name` / `source_folder` / `source_root` are the Contract A
§A.3 amendment 2026-10-11; papers written without them stand for stores built before it,
papers without `source_root` for the amendment's first draft.
"""

from __future__ import annotations

from pathlib import Path

from belegwerk_search import open_index
from belegwerk_search.cli import run
from belegwerk_search.index import PROFILE_ID
from belegwerk_search.store import locate_paper, open_store, read_source_file

from .fixture_store import FixtureStore, _write_paper
from .test_metadata import _create_zotero_copy
from .test_user_profile import STORE_ID, _last_json, _library_profile, _write_profile


def _add_named_papers(store: FixtureStore) -> dict[str, str]:
    documents = store.root / "documents"
    named = {
        "bescheid": ("Bescheid 2025-03-01.pdf", "Mandant A/Bescheide"),
        "urteil": ("Urteil v. 3.5.2024.PDF", ""),
        "ohne_ordner": ("Schreiben vom 3. März", None),
        "leer": (None, None),
    }
    return {
        key: _write_paper(documents, f"named-{key}", item_key=None, source_file=value)
        for key, value in named.items()
    }


def _use_profile(data: Path, store: FixtureStore, source: str) -> None:
    _write_profile(data, _library_profile(store, f'metadata_source = "{source}"\n'))


def test_receipt_columns_read_as_null_when_absent(fixture_store: FixtureStore) -> None:
    named = _add_named_papers(fixture_store)
    store = open_store(fixture_store.root)
    old = locate_paper(store, fixture_store.documents["plain"])
    assert read_source_file(old) == (None, None, None)  # receipt without the columns
    assert read_source_file(locate_paper(store, named["leer"])) == (None,) * 3
    assert read_source_file(locate_paper(store, named["bescheid"])) == (
        "Bescheid 2025-03-01.pdf",
        "Mandant A/Bescheide",
        None,  # no source_root column
    )


def test_files_source_names_documents_hits_and_collections(
    fixture_store: FixtureStore, isolated_data_folder: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(isolated_data_folder))  # no ~/Zotero to fall to
    named = _add_named_papers(fixture_store)
    _use_profile(isolated_data_folder, fixture_store, "files")
    assert run(["build"]) == 0
    assert _last_json(capsys.readouterr().out)["metadata_filled"] == 3
    index = open_index(isolated_data_folder / "indexes" / STORE_ID / PROFILE_ID)

    bescheid = index.document(named["bescheid"])
    assert bescheid.title == "Bescheid 2025-03-01"
    assert bescheid.collections == ["Mandant A/Bescheide"]
    assert (bescheid.authors, bescheid.year) == ([], None)
    urteil = index.document(named["urteil"])
    assert (urteil.title, urteil.collections) == ("Urteil v. 3.5.2024", [])
    assert index.document(named["ohne_ordner"]).title == "Schreiben vom 3. März"
    for doc_id in (named["leer"], fixture_store.documents["plain"]):
        assert index.document(doc_id).title is None  # NULL or a pre-amendment receipt
        assert index.document(doc_id).collections == []

    hits = index.search("evidence", mode="lexical", doc_ids=[named["bescheid"]])
    assert hits and {hit.title for hit in hits} == {"Bescheid 2025-03-01"}
    assert [doc.doc_id for doc in index.papers(title="bescheid")] == [named["bescheid"]]
    assert [doc.doc_id for doc in index.papers(collection="bescheide")] == [
        named["bescheid"]
    ]
    assert index.collections() == [("Mandant A/Bescheide", 1)]


def test_rebuild_names_papers_indexed_before(
    fixture_store: FixtureStore, isolated_data_folder: Path, capsys
) -> None:
    named = _add_named_papers(fixture_store)
    _use_profile(isolated_data_folder, fixture_store, "none")
    assert run(["build"]) == 0
    index_dir = isolated_data_folder / "indexes" / STORE_ID / PROFILE_ID
    assert open_index(index_dir).document(named["bescheid"]).title is None

    _use_profile(isolated_data_folder, fixture_store, "files")
    capsys.readouterr()
    assert run(["build"]) == 0
    report = _last_json(capsys.readouterr().out)
    assert report["papers_attempted"] == 0 and report["metadata_filled"] == 3
    assert open_index(index_dir).document(named["bescheid"]).title == (
        "Bescheid 2025-03-01"
    )


def test_zotero_flag_beats_files_profile(
    fixture_store: FixtureStore, isolated_data_folder: Path, tmp_path: Path
) -> None:
    named = _add_named_papers(fixture_store)
    zotero = tmp_path / "zotero-copy.sqlite"
    _create_zotero_copy(zotero)
    _use_profile(isolated_data_folder, fixture_store, "files")
    assert run(["build", "--zotero-sqlite", str(zotero)]) == 0
    index = open_index(isolated_data_folder / "indexes" / STORE_ID / PROFILE_ID)
    assert (
        index.document(fixture_store.documents["plain"]).title
        == "Die Äquivalenzmessung"
    )
    assert index.document(named["bescheid"]).title is None  # no Zotero item


def test_collection_carries_the_intake_root_name(
    fixture_store: FixtureStore, isolated_data_folder: Path
) -> None:
    documents = fixture_store.root / "documents"
    receipts = {
        "datenschutz": ("A.pdf", "Bescheide", "/eingang/Datenschutz"),
        "bfd": ("B.pdf", "Bescheide", "/eingang/BFD/"),
        "bfd_wurzel": ("C.pdf", "", "/eingang/BFD"),
        "ohne_wurzel": ("D.pdf", "Bescheide", None),
        "nur_wurzel": ("E.pdf", None, "/eingang/Datenschutz"),
    }
    named = {
        key: _write_paper(documents, f"root-{key}", item_key=None, source_file=value)
        for key, value in receipts.items()
    }
    _use_profile(isolated_data_folder, fixture_store, "files")
    assert run(["build"]) == 0
    index = open_index(isolated_data_folder / "indexes" / STORE_ID / PROFILE_ID)
    collections = {key: index.document(doc).collections for key, doc in named.items()}
    assert collections == {
        "datenschutz": ["Datenschutz/Bescheide"],
        "bfd": ["BFD/Bescheide"],
        "bfd_wurzel": ["BFD"],
        "ohne_wurzel": ["Bescheide"],
        "nur_wurzel": ["Datenschutz"],
    }
    found = {doc.doc_id for doc in index.papers(collection="datenschutz")}
    assert found == {named["datenschutz"], named["nur_wurzel"]}
