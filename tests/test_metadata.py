from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from belegwerk_search.metadata import import_zotero_metadata


def _create_index(path: Path, *, optional_columns: bool = True) -> None:
    connection = sqlite3.connect(path)
    optional = ", venue TEXT, doi TEXT" if optional_columns else ""
    connection.execute(
        "CREATE TABLE documents("
        "doc_id TEXT PRIMARY KEY, item_key TEXT, title TEXT, authors_json TEXT, "
        f"year INTEGER, collections_json TEXT{optional})"
    )
    placeholders = ",".join("?" for _ in range(8 if optional_columns else 6))
    connection.executemany(
        f"INSERT INTO documents VALUES({placeholders})",
        [
            (
                "doc_matched",
                "ITEM1",
                "stale title",
                '["stale author"]',
                1900,
                '["stale collection"]',
                "stale venue",
                "stale doi",
            )[: 8 if optional_columns else 6],
            (
                "doc_sparse",
                "ITEM2",
                None,
                None,
                None,
                None,
                None,
                None,
            )[: 8 if optional_columns else 6],
            (
                "doc_missing",
                "ABSENT",
                "keep missing",
                '["keep"]',
                1999,
                '["keep"]',
                "keep venue",
                "keep doi",
            )[: 8 if optional_columns else 6],
            (
                "doc_no_key",
                None,
                "keep no key",
                '["keep"]',
                1988,
                '["keep"]',
                "keep venue",
                "keep doi",
            )[: 8 if optional_columns else 6],
        ],
    )
    connection.commit()
    connection.close()


def _create_zotero_copy(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE items(itemID INTEGER PRIMARY KEY, key TEXT UNIQUE);
        CREATE TABLE fields(fieldID INTEGER PRIMARY KEY, fieldName TEXT);
        CREATE TABLE itemData(itemID INTEGER, fieldID INTEGER, valueID INTEGER);
        CREATE TABLE itemDataValues(valueID INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE creators(
            creatorID INTEGER PRIMARY KEY, firstName TEXT, lastName TEXT
        );
        CREATE TABLE itemCreators(
            itemID INTEGER, creatorID INTEGER, orderIndex INTEGER,
            creatorTypeID INTEGER
        );
        CREATE TABLE creatorTypes(
            creatorTypeID INTEGER PRIMARY KEY, creatorType TEXT
        );
        CREATE TABLE collections(
            collectionID INTEGER PRIMARY KEY, collectionName TEXT
        );
        CREATE TABLE collectionItems(collectionID INTEGER, itemID INTEGER);
        """
    )
    connection.executemany(
        "INSERT INTO items VALUES(?,?)", [(1, "ITEM1"), (2, "ITEM2"), (3, "OTHER")]
    )
    connection.executemany(
        "INSERT INTO fields VALUES(?,?)",
        [
            (1, "title"),
            (2, "date"),
            (3, "publicationTitle"),
            (4, "DOI"),
            (5, "bookTitle"),
        ],
    )
    connection.executemany(
        "INSERT INTO itemDataValues VALUES(?,?)",
        [
            (1, "Die Äquivalenzmessung"),
            (2, "2024-08-21"),
            (3, "Zeitschrift für Tests"),
            (4, "10.1234/example"),
            (5, "Sparse item"),
            (6, "n.d."),
            (7, "Unrelated item"),
        ],
    )
    connection.executemany(
        "INSERT INTO itemData VALUES(?,?,?)",
        [(1, 1, 1), (1, 2, 2), (1, 3, 3), (1, 4, 4), (2, 1, 5), (2, 2, 6), (3, 1, 7)],
    )
    connection.executemany(
        "INSERT INTO creators VALUES(?,?,?)",
        [(10, "Alex A.", "Exampleauthor"), (11, "Jamie", "Examplecollaborator")],
    )
    connection.executemany(
        "INSERT INTO creatorTypes VALUES(?,?)", [(1, "author"), (3, "editor")]
    )
    connection.executemany(
        "INSERT INTO itemCreators VALUES(?,?,?,?)", [(1, 10, 1, 1), (1, 11, 0, 1)]
    )
    connection.executemany(
        "INSERT INTO collections VALUES(?,?)",
        [(8, "Measurement Examples"), (4, "Core")],
    )
    connection.executemany("INSERT INTO collectionItems VALUES(?,?)", [(8, 1), (4, 1)])
    connection.commit()
    connection.close()


def test_import_fills_metadata_and_never_changes_zotero_copy(tmp_path: Path) -> None:
    index_dir = tmp_path / "profile"
    index_dir.mkdir()
    index_path = index_dir / "index.sqlite"
    zotero_path = tmp_path / "zotero-copy.sqlite"
    _create_index(index_path)
    _create_zotero_copy(zotero_path)
    before = (zotero_path.read_bytes(), zotero_path.stat().st_mtime_ns)

    report = import_zotero_metadata(index_dir, zotero_path)

    after = (zotero_path.read_bytes(), zotero_path.stat().st_mtime_ns)
    assert after == before
    assert report.documents == 4
    assert report.documents_with_item_key == 3
    assert report.matched_items == 2
    assert report.unmatched_items == 1
    assert report.updated_documents == 2
    connection = sqlite3.connect(index_path)
    matched = connection.execute(
        "SELECT title, authors_json, year, collections_json, venue, doi "
        "FROM documents WHERE doc_id='doc_matched'"
    ).fetchone()
    sparse = connection.execute(
        "SELECT title, authors_json, year, collections_json, venue, doi "
        "FROM documents WHERE doc_id='doc_sparse'"
    ).fetchone()
    missing = connection.execute(
        "SELECT title, authors_json, year, collections_json, venue, doi "
        "FROM documents WHERE doc_id='doc_missing'"
    ).fetchone()
    no_key = connection.execute(
        "SELECT title, authors_json, year, collections_json, venue, doi "
        "FROM documents WHERE doc_id='doc_no_key'"
    ).fetchone()
    connection.close()
    assert matched == (
        "Die Äquivalenzmessung",
        json.dumps(
            [
                {"lastName": "Examplecollaborator", "firstName": "Jamie"},
                {"lastName": "Exampleauthor", "firstName": "Alex A."},
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        2024,
        '["Core","Measurement Examples"]',
        "Zeitschrift für Tests",
        "10.1234/example",
    )
    assert sparse == ("Sparse item", "[]", None, "[]", None, None)
    assert missing == (
        "keep missing",
        '["keep"]',
        1999,
        '["keep"]',
        "keep venue",
        "keep doi",
    )
    assert no_key == (
        "keep no key",
        '["keep"]',
        1988,
        '["keep"]',
        "keep venue",
        "keep doi",
    )


def test_import_accepts_open_index_connection_without_optional_columns(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "index.sqlite"
    zotero_path = tmp_path / "zotero-copy.sqlite"
    _create_index(index_path, optional_columns=False)
    _create_zotero_copy(zotero_path)
    connection = sqlite3.connect(index_path)

    first = import_zotero_metadata(connection, zotero_path)
    second = import_zotero_metadata(connection, zotero_path)

    assert first.updated_documents == second.updated_documents == 2
    assert connection.execute("SELECT count(*) FROM documents").fetchone()[0] == 4
    assert (
        connection.execute(
            "SELECT title FROM documents WHERE doc_id='doc_matched'"
        ).fetchone()[0]
        == "Die Äquivalenzmessung"
    )
    connection.close()


def test_import_report_counts_documents_when_item_keys_repeat(tmp_path: Path) -> None:
    index_path = tmp_path / "index.sqlite"
    zotero_path = tmp_path / "zotero-copy.sqlite"
    _create_index(index_path)
    _create_zotero_copy(zotero_path)
    connection = sqlite3.connect(index_path)
    connection.execute(
        "INSERT INTO documents VALUES(?,?,?,?,?,?,?,?)",
        ("doc_duplicate", "ITEM1", None, None, None, None, None, None),
    )
    connection.commit()
    connection.close()

    report = import_zotero_metadata(index_path, zotero_path)

    assert report.documents == 5
    assert report.documents_with_item_key == 4
    assert report.matched_items == 3
    assert report.unmatched_items == 1
    assert report.updated_documents == 3


def test_import_rejects_an_incomplete_zotero_copy_before_writing(
    tmp_path: Path,
) -> None:
    index_path = tmp_path / "index.sqlite"
    zotero_path = tmp_path / "incomplete.sqlite"
    _create_index(index_path)
    connection = sqlite3.connect(zotero_path)
    connection.execute("CREATE TABLE items(itemID INTEGER, key TEXT)")
    connection.commit()
    connection.close()

    with pytest.raises(ValueError, match="itemData.*missing columns"):
        import_zotero_metadata(index_path, zotero_path)

    connection = sqlite3.connect(index_path)
    title = connection.execute(
        "SELECT title FROM documents WHERE doc_id='doc_matched'"
    ).fetchone()[0]
    connection.close()
    assert title == "stale title"


def _chapter_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """An index of two documents beside a Zotero copy holding a chapter and a book."""

    index_dir = tmp_path / "profile"
    index_dir.mkdir()
    index_path = index_dir / "index.sqlite"
    connection = sqlite3.connect(index_path)
    connection.execute(
        "CREATE TABLE documents("
        "doc_id TEXT PRIMARY KEY, item_key TEXT, title TEXT, authors_json TEXT, "
        "year INTEGER, collections_json TEXT, venue TEXT, doi TEXT)"
    )
    connection.executemany(
        "INSERT INTO documents VALUES(?,?,?,?,?,?,?,?)",
        [
            ("doc_chapter", "CHAP", None, None, None, None, None, None),
            ("doc_volume", "VOL", None, None, None, None, None, None),
        ],
    )
    connection.commit()
    connection.close()

    zotero_path = tmp_path / "zotero-copy.sqlite"
    connection = sqlite3.connect(zotero_path)
    connection.executescript(
        """
        CREATE TABLE items(itemID INTEGER PRIMARY KEY, key TEXT UNIQUE);
        CREATE TABLE fields(fieldID INTEGER PRIMARY KEY, fieldName TEXT);
        CREATE TABLE itemData(itemID INTEGER, fieldID INTEGER, valueID INTEGER);
        CREATE TABLE itemDataValues(valueID INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE creators(
            creatorID INTEGER PRIMARY KEY, firstName TEXT, lastName TEXT
        );
        CREATE TABLE itemCreators(
            itemID INTEGER, creatorID INTEGER, orderIndex INTEGER,
            creatorTypeID INTEGER
        );
        CREATE TABLE creatorTypes(
            creatorTypeID INTEGER PRIMARY KEY, creatorType TEXT
        );
        CREATE TABLE collections(
            collectionID INTEGER PRIMARY KEY, collectionName TEXT
        );
        CREATE TABLE collectionItems(collectionID INTEGER, itemID INTEGER);
        """
    )
    connection.executemany("INSERT INTO items VALUES(?,?)", [(1, "CHAP"), (2, "VOL")])
    connection.executemany(
        "INSERT INTO fields VALUES(?,?)",
        [(1, "title"), (3, "publicationTitle"), (5, "bookTitle")],
    )
    connection.executemany(
        "INSERT INTO itemDataValues VALUES(?,?)",
        [
            (1, "Zur Auswertung der Beispielmessung"),
            (2, "Beispiele fuer ein erfundenes Experiment"),
            (3, "Beispiele fuer ein erfundenes Experiment"),
        ],
    )
    connection.executemany(
        "INSERT INTO itemData VALUES(?,?,?)",
        [(1, 1, 1), (1, 5, 2), (2, 1, 3)],
    )
    connection.executemany(
        "INSERT INTO creators VALUES(?,?,?)",
        [(10, "Alex", "Exampleauthor"), (11, "Jamie", "Exampleeditor")],
    )
    connection.executemany(
        "INSERT INTO creatorTypes VALUES(?,?)", [(1, "author"), (3, "editor")]
    )
    connection.executemany(
        "INSERT INTO itemCreators VALUES(?,?,?,?)",
        [(1, 10, 0, 1), (1, 11, 1, 3), (2, 11, 0, 3)],
    )
    connection.commit()
    connection.close()
    return index_dir, zotero_path


def test_editor_of_a_chapter_is_not_recorded_as_its_author(tmp_path: Path) -> None:
    index_dir, zotero_path = _chapter_fixture(tmp_path)

    import_zotero_metadata(index_dir, zotero_path)

    connection = sqlite3.connect(index_dir / "index.sqlite")
    authors = connection.execute(
        "SELECT authors_json FROM documents WHERE doc_id='doc_chapter'"
    ).fetchone()[0]
    connection.close()
    assert json.loads(authors) == [{"lastName": "Exampleauthor", "firstName": "Alex"}]


def test_edited_volume_without_an_author_keeps_its_editor(tmp_path: Path) -> None:
    index_dir, zotero_path = _chapter_fixture(tmp_path)

    import_zotero_metadata(index_dir, zotero_path)

    connection = sqlite3.connect(index_dir / "index.sqlite")
    authors = connection.execute(
        "SELECT authors_json FROM documents WHERE doc_id='doc_volume'"
    ).fetchone()[0]
    connection.close()
    assert json.loads(authors) == [{"lastName": "Exampleeditor", "firstName": "Jamie"}]


def test_book_title_stands_as_the_venue_of_a_chapter(tmp_path: Path) -> None:
    index_dir, zotero_path = _chapter_fixture(tmp_path)

    import_zotero_metadata(index_dir, zotero_path)

    connection = sqlite3.connect(index_dir / "index.sqlite")
    venue = connection.execute(
        "SELECT venue FROM documents WHERE doc_id='doc_chapter'"
    ).fetchone()[0]
    connection.close()
    assert venue == "Beispiele fuer ein erfundenes Experiment"
