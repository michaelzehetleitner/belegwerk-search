"""Contract B §B.7 V5 — the printed folio recovered from the store's furniture rows."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path

import pytest
import sqlite_vec

from belegwerk_search import Pagination, PrintedPage, open_index
from belegwerk_search.index import PROFILE_ID, build_index
from belegwerk_search.metadata import import_zotero_metadata
from belegwerk_search.pagination import fit_pagination, parse_range, read_furniture
from belegwerk_search.store import open_store

from .fixture_store import FixtureStore


def _payload(page_no: int, text: str, role: str) -> str:
    """The docling furniture payload as Contract A stores it: folio in item.text,

    page in item.prov[0].page_no (1-based). The row's own page_index column is NULL.
    """

    return json.dumps(
        {
            "content_layer": "furniture",
            "item": {
                "content_layer": "furniture",
                "label": role,
                "orig": text,
                "text": text,
                "prov": [
                    {
                        "bbox": {"b": 40.0, "l": 63.0, "r": 380.0, "t": 52.0},
                        "charspan": [0, len(text)],
                        "page_no": page_no,
                    }
                ],
                "self_ref": f"#/texts/{page_no}",
            },
            "source_ref": f"#/texts/{page_no}",
        },
        ensure_ascii=False,
    )


def _insert_furniture(
    connection: sqlite3.Connection,
    rows: Iterable[tuple[int, str]],
    *,
    role: str = "page_header",
    first_ordinal: int = 900,
) -> None:
    connection.executemany(
        "INSERT INTO structure(ordinal,record_id,kind,role,source,payload,page_index) "
        "VALUES(?,?,'furniture_role',?,'docling',?,NULL)",
        [
            (first_ordinal + offset, f"furniture-{first_ordinal + offset}", role, blob)
            for offset, blob in enumerate(
                _payload(page_no, text, role) for page_no, text in rows
            )
        ],
    )


def _paginate(
    rows: Sequence[tuple[int, str]], *, pages: str | None = None
) -> Pagination:
    """Run the whole reading path over one paper's furniture rows, in memory."""

    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE structure(ordinal INTEGER, record_id TEXT, kind TEXT, "
        "role TEXT, source TEXT, payload BLOB, page_index INTEGER)"
    )
    _insert_furniture(connection, rows)
    furniture_pages, reads = read_furniture(connection)
    connection.close()
    return fit_pagination("zot_fixture", furniture_pages, reads, parse_range(pages))


def test_clean_arabic_sequence_is_read_page_by_page() -> None:
    result = _paginate([(page + 1, str(1425 + page)) for page in range(10)])

    assert result.fit == (1, 1425)
    assert result.support == 10
    assert result.kind == "arabic"
    assert result.prefix is None
    assert result.pages[4] == PrintedPage(4, "1429", "folio", "read")
    assert [page.printed_page for page in result.pages.values()] == [
        str(1425 + page) for page in range(10)
    ]


def test_running_head_folio_at_either_edge_is_one_sequence() -> None:
    rows = []
    for page in range(12):
        folio = 22 + page
        rows.append(
            (page + 1, f"{folio} Alex Exampleauthor, Beispielmessungen")
            if folio % 2 == 0
            else (page + 1, f"eines erfundenen Experiments {folio}")
        )

    result = _paginate(rows)

    assert result.fit == (1, 22)
    assert result.support == 12
    assert result.pages[7].printed_page == "29"


def test_two_up_scan_prints_the_page_pair() -> None:
    rows: list[tuple[int, str]] = []
    for page in range(8):
        rows.append((page + 1, str(124 + 2 * page)))
        rows.append((page + 1, str(125 + 2 * page)))

    result = _paginate(rows)

    assert result.fit == (2, 124)
    assert result.pages[0].printed_page == "124-125"
    assert result.pages[3].printed_page == "130-131"


def test_roman_front_matter_keeps_the_numeral_as_printed() -> None:
    numerals = ("III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")
    result = _paginate([(page + 1, numerals[page]) for page in range(10)])

    assert result.kind == "roman"
    assert result.fit == (1, 3)
    assert result.pages[0].printed_page == "III"
    assert result.pages[9].printed_page == "XII"


def test_prefixed_folio_records_its_prefix() -> None:
    result = _paginate([(page + 1, f"S{174 + page}") for page in range(8)])

    assert result.kind == "prefixed"
    assert result.prefix == "S"
    assert result.fit == (1, 174)
    assert result.pages[6].printed_page == "S180"


def test_a_page_without_a_folio_is_absent_never_guessed() -> None:
    rows = [(page + 1, str(101 + page)) for page in range(10)]
    rows[5] = (6, "Journal of Cleaner Production")

    result = _paginate(rows)

    assert result.support == 9
    assert 5 not in result.pages
    assert result.pages[6].printed_page == "107"
    assert all(page.basis == "read" for page in result.pages.values())


def test_a_fit_below_the_support_threshold_returns_no_pages_at_all() -> None:
    rows: list[tuple[int, str]] = [
        (page + 1, "Zeitschrift fur Psychologie") for page in range(20)
    ]
    rows[3] = (4, "77")
    rows[4] = (5, "78")

    result = _paginate(rows)

    assert result.support == 2
    assert result.pages == {}


def test_no_furniture_at_all_yields_an_empty_pagination() -> None:
    result = _paginate([])

    assert result == Pagination("zot_fixture", (0, 0), 0, "arabic", None, {})


def test_elsevier_running_head_volume_year_and_page_span_lose_to_the_folio() -> None:
    head = "L. Watkins et al. / Journal of Cleaner Production 134 (2016) 137−146"
    result = _paginate([(page + 1, f"{137 + page} {head}") for page in range(10)])

    assert result.fit == (1, 137)
    assert result.pages[4].printed_page == "141"


def test_article_of_n_total_loses_to_the_incrementing_page() -> None:
    result = _paginate(
        [(page + 1, f"Art. 30, page {page + 1} of 8") for page in range(8)]
    )

    assert result.fit == (1, 1)
    assert result.pages[3].printed_page == "4"


def test_a_court_stamp_over_a_journal_head_loses_to_the_journal_folio() -> None:
    stamp = "Case 2:10-cv-02911-JAM -EFB Document 49-8 Filed 01/11/12"
    head = "J.C. Babcock et al. / Clinical Psychology Review 23 (2004) 1023–1053"
    rows: list[tuple[int, str]] = []
    for page in range(12):
        rows.append((page + 1, f"{stamp} Page {15 + page} of 32"))
        rows.append((page + 1, f"{head} {1036 + page}"))

    result = _paginate(rows)

    assert result.fit == (1, 1036)
    assert result.pages[0].printed_page == "1036"
    assert result.pages[11].printed_page == "1047"


def test_a_constant_publisher_logo_footer_never_wins_a_vote() -> None:
    rows: list[tuple[int, str]] = []
    for page in range(10):
        rows.append((page + 1, str(100 + page)))
        rows.append((page + 1, "123"))

    result = _paginate(rows)

    assert result.fit == (1, 100)
    assert result.pages[9].printed_page == "109"


def test_an_xxx_placeholder_head_leaves_the_folio_standing() -> None:
    rows: list[tuple[int, str]] = []
    for page in range(10):
        rows.append((page + 1, "Journal of Vocational Behavior xxx (2016) xxx–xxx"))
        rows.append((page + 1, str(41 + page)))

    result = _paginate(rows)

    assert result.fit == (1, 41)
    assert result.pages[2].printed_page == "43"


def test_a_german_chapter_number_leading_the_head_loses_to_the_folio() -> None:
    rows: list[tuple[int, str]] = []
    for page in range(10):
        rows.append((page + 1, "7 Das multiple-select-Format"))
        rows.append((page + 1, str(174 + page)))

    result = _paginate(rows)

    assert result.fit == (1, 174)
    assert result.pages[5].printed_page == "179"


def test_a_folio_inside_the_zotero_range_wins_and_is_reported_as_folio() -> None:
    result = _paginate(
        [(page + 1, str(1425 + page)) for page in range(10)], pages="1425-1434"
    )

    assert result.pages[4] == PrintedPage(4, "1429", "folio", "read")


def test_a_folio_outside_the_zotero_range_is_self_pagination() -> None:
    result = _paginate(
        [(page + 1, f"0{page + 1}") for page in range(9)], pages="1425-1433"
    )

    assert result.fit == (1, 1)
    assert result.pages[0] == PrintedPage(0, "1425", "series", "read")
    assert result.pages[5].printed_page == "1430"
    assert all(page.source == "series" for page in result.pages.values())


def test_a_folio_range_that_only_touches_the_zotero_range_stays_a_folio() -> None:
    rows: list[tuple[int, str]] = []
    for page in range(10):
        rows.append((page + 1, str(200 + 2 * page)))
        rows.append((page + 1, str(201 + 2 * page)))

    result = _paginate(rows, pages="201-218")

    assert result.fit == (2, 200)
    assert result.pages[0] == PrintedPage(0, "200-201", "folio", "read")


def test_a_two_up_scan_outside_the_zotero_range_keeps_advancing_by_two() -> None:
    rows: list[tuple[int, str]] = []
    for page in range(6):
        rows.append((page + 1, str(1 + 2 * page)))
        rows.append((page + 1, str(2 + 2 * page)))

    result = _paginate(rows, pages="645-656")

    assert result.fit == (2, 1)
    assert result.pages[0] == PrintedPage(0, "645-646", "series", "read")
    assert result.pages[1].printed_page == "647-648"


def test_a_journal_folio_far_from_a_lone_zotero_number_is_not_overwritten() -> None:
    result = _paginate([(page + 1, str(2847 + page)) for page in range(10)], pages="7")

    assert result.fit == (1, 2847)
    assert result.pages[0] == PrintedPage(0, "2847", "folio", "read")


def test_zotero_ranges_are_parsed_including_the_abbreviated_second_number() -> None:
    assert parse_range("1425-1449") == (1425, 1449)
    assert parse_range("1425–49") == (1425, 1449)
    assert parse_range("289") == (289, 289)
    assert parse_range(None) is None
    assert parse_range("S174-S180") is None
    assert parse_range("e0123456") is None
    assert parse_range("703280") is None


def _open_index_sqlite(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.enable_load_extension(True)
    try:
        sqlite_vec.load(connection)
    finally:
        connection.enable_load_extension(False)
    return connection


def _digest(connection: sqlite3.Connection, statement: str) -> str:
    digest = hashlib.sha256()
    for row in connection.execute(statement):
        digest.update(repr(tuple(row)).encode("utf-8"))
    return digest.hexdigest()


def _zotero_copy(path: Path, *, pages: str = "1425-1434") -> None:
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
        CREATE TABLE collections(collectionID INTEGER PRIMARY KEY, collectionName TEXT);
        CREATE TABLE collectionItems(collectionID INTEGER, itemID INTEGER);
        INSERT INTO items VALUES(1,'ITEM1');
        INSERT INTO fields VALUES(1,'title'),(2,'date'),(3,'publicationTitle'),
                                 (4,'DOI'),(5,'pages'),(6,'numPages');
        """
    )
    connection.executemany(
        "INSERT INTO itemDataValues VALUES(?,?)",
        [
            (1, "Authoritarianism"),
            (2, "2005-11"),
            (3, "PSPB"),
            (4, "10.1/x"),
            (5, pages),
            (6, "999"),
        ],
    )
    connection.executemany(
        "INSERT INTO itemData VALUES(?,?,?)",
        [(1, 1, 1), (1, 2, 2), (1, 3, 3), (1, 4, 4), (1, 5, 5), (1, 6, 6)],
    )
    connection.commit()
    connection.close()


def test_pagination_reads_the_store_on_demand_and_leaves_it_untouched(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    doc_id = fixture_store.documents["plain"]
    paper = fixture_store.root / "documents" / doc_id / "paper.sqlite"
    with sqlite3.connect(paper) as connection:
        _insert_furniture(
            connection, [(page + 1, str(1425 + page)) for page in range(10)]
        )
    before = (paper.stat().st_size, paper.stat().st_mtime_ns)
    index_dir, _ = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID
    )
    index = open_index(index_dir)

    result = index.pagination(doc_id)

    assert result.doc_id == doc_id
    assert result.fit == (1, 1425)
    assert result.pages[4].printed_page == "1429"
    assert result.pages[4].source == "folio"
    assert index.pagination(fixture_store.documents["ocr"]).pages == {}
    with pytest.raises(KeyError):
        index.pagination("zot_absent")
    assert index.document(doc_id).pages is None
    assert (paper.stat().st_size, paper.stat().st_mtime_ns) == before


def test_importing_the_zotero_page_range_switches_the_source_and_spares_the_chunks(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    doc_id = fixture_store.documents["plain"]
    paper = fixture_store.root / "documents" / doc_id / "paper.sqlite"
    with sqlite3.connect(paper) as connection:
        _insert_furniture(connection, [(page + 1, f"0{page + 1}") for page in range(9)])
    index_dir, _ = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID
    )
    zotero_path = tmp_path / "zotero-copy.sqlite"
    _zotero_copy(zotero_path, pages="1425-1433")
    connection = _open_index_sqlite(index_dir / "index.sqlite")
    chunks = _digest(connection, "SELECT * FROM chunks ORDER BY rowid")
    vectors = _digest(
        connection, "SELECT chunk_rowid, embedding FROM vectors ORDER BY chunk_rowid"
    )
    connection.close()

    import_zotero_metadata(index_dir, zotero_path)

    connection = _open_index_sqlite(index_dir / "index.sqlite")
    assert _digest(connection, "SELECT * FROM chunks ORDER BY rowid") == chunks
    assert (
        _digest(
            connection,
            "SELECT chunk_rowid, embedding FROM vectors ORDER BY chunk_rowid",
        )
        == vectors
    )
    connection.close()
    index = open_index(index_dir)
    assert index.document(doc_id).pages == "1425-1433"

    result = index.pagination(doc_id)

    assert result.fit == (1, 1)
    assert result.pages[0] == PrintedPage(0, "1425", "series", "read")
    assert result.pages[8].printed_page == "1433"
