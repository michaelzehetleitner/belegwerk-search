from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import string
import struct
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from belegwerk_search import (
    Chunk,
    Document,
    Geometry,
    Hit,
    Index,
    Locator,
    PageGeometry,
    Rendering,
    Section,
    Status,
    Table,
    TableInfo,
    open_index,
)
from belegwerk_search import api as search_api
from belegwerk_search.index import PROFILE_ID, build_index
from belegwerk_search.query import _safe_match, lexical_fold, lexical_query
from belegwerk_search.store import open_store
from belegwerk_search.user_profile import find_data_folder, read_user_profile

from .fixture_store import FixtureStore, create_fixture_store

# Captured at collection, before the autouse fixture empties the data folder per test.
_REAL_DATA_FOLDER = find_data_folder() if os.environ.get("BELEGWERK_DATA") else None


def test_sections_group_fake_index_chunks_and_references() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE documents(doc_id TEXT PRIMARY KEY)")
    connection.execute(
        "CREATE TABLE chunks(doc_id TEXT, ordinal INTEGER, text_start INTEGER, "
        "text_end INTEGER, role TEXT, heading_path_json TEXT, pages_json TEXT)"
    )
    connection.executemany(
        "INSERT INTO documents VALUES (?)", [("headings",), ("references",), ("empty",)]
    )
    connection.executemany(
        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("headings", 0, 0, 10, "body", "[]", "[1]"),
            ("headings", 1, 10, 20, "body", '["Introduction"]', "[1]"),
            ("headings", 2, 20, 30, "body", "[]", "[2]"),
            ("headings", 3, 30, 40, "body", '["Methods"]', "[3]"),
            ("headings", 4, 40, 50, "body", '["Results"]', "[4]"),
            ("references", 0, 100, 110, "bibliography", "[]", "[7]"),
            ("references", 1, 110, 120, "bibliography", '["Other"]', "[8, 7]"),
        ],
    )
    index = object.__new__(Index)
    index._connection = connection

    assert index.sections("headings") == [
        Section(0, [], 0, 10, [1], 1),
        Section(1, ["Introduction"], 10, 30, [1, 2], 2),
        Section(2, ["Methods"], 30, 40, [3], 1),
        Section(3, ["Results"], 40, 50, [4], 1),
    ]
    assert index.sections("references") == [
        Section(0, ["References"], 100, 120, [7, 8], 2)
    ]
    assert index.sections("empty") == []


def _real_index_dir() -> Path | None:
    """The live index: $BW_SEARCH_REAL_INDEX, else the person's profile (F.6 rule 3)."""
    if configured := os.environ.get("BW_SEARCH_REAL_INDEX"):
        return Path(configured)
    if _REAL_DATA_FOLDER is None:
        return None
    settings = read_user_profile(_REAL_DATA_FOLDER)
    store_root, name = settings.store_root, settings.index_profile
    if store_root is None or name is None:
        return None
    if not (store_root / "store-format.json").is_file():
        return None
    return settings.indexes / open_store(store_root).store_instance_id / name


def test_sections_real_store_smoke() -> None:
    index_dir = _real_index_dir()
    if index_dir is None or not (index_dir / "index.sqlite").is_file():
        pytest.skip("set BW_SEARCH_REAL_INDEX or a profile for the real index")
    index = open_index(index_dir)
    rows = index._connection.execute(
        "SELECT DISTINCT doc_id FROM chunks ORDER BY doc_id LIMIT 2"
    ).fetchall()
    if not rows:
        pytest.skip("the explicitly selected index has no chunked documents")
    for (doc_id,) in rows:
        started = time.perf_counter()
        sections = index.sections(doc_id)
        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"section_count={len(sections)} wall_ms={elapsed_ms:.3f}")
        assert sections
        assert elapsed_ms <= 50


def test_tables_read_on_demand_parse_cells_and_preserve_store(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    def add_table(doc_id: str, *, missing_headers: bool = False) -> None:
        paper = fixture_store.root / "documents" / doc_id / "paper.sqlite"
        with sqlite3.connect(paper) as connection:
            connection.execute("DELETE FROM structure WHERE kind='table_serialisation'")
            statements = []
            for row in range(3):
                for column in range(3):
                    column_header = (
                        "" if missing_headers and column == 2 else f"C{column}"
                    )
                    text = (
                        f"Table T. Row: R{row}. Column: {column_header}. "
                        f"Value: V{row}{column}."
                    )
                    statements.append(
                        {
                            "cell_bbox": [
                                column * 100,
                                row * 100,
                                column * 100 + 80,
                                row * 100 + 40,
                            ],
                            "page_index": row,
                            "text": text,
                        }
                    )
            payload = {
                "caption": "Fixture table",
                "label": "T",
                "page_index": 4,
                "table_bbox": [1, 2, 301, 242],
                "statements": statements,
                "column_header_source": "marked",
                "row_header_source": "marked",
            }
            connection.execute(
                "INSERT INTO structure(ordinal,record_id,kind,payload) VALUES(?,?,?,?)",
                (999, f"{doc_id}-table", "table_serialisation", json.dumps(payload)),
            )

    marked_doc = fixture_store.documents["plain"]
    missing_doc = fixture_store.documents["ocr"]
    add_table(marked_doc)
    add_table(missing_doc, missing_headers=True)
    paper = fixture_store.root / "documents" / marked_doc / "paper.sqlite"
    before = (paper.stat().st_size, paper.stat().st_mtime_ns)
    index = open_index(_built_index(fixture_store, tmp_path))

    infos = index.tables(marked_doc)
    assert infos == [
        TableInfo(
            0, "T", "Fixture table", 4, "5", [1.0, 2.0, 301.0, 242.0], 3, 3, 9, "marked"
        )
    ]
    table = index.table(marked_doc, 0)
    assert isinstance(table, Table)
    assert table.row_headers == ["R0", "R1", "R2"]
    assert table.column_headers == ["C0", "C1", "C2"]
    assert table.cells[4].row == 1 and table.cells[4].column == 1
    assert table.cells[4].value == "V11"
    assert table.cells[4].page_index == 1
    assert index.tables(missing_doc)[0].header_quality == "missing"
    assert index.tables(fixture_store.documents["empty_text"]) == []
    with pytest.raises(IndexError):
        index.table(marked_doc, 1)
    assert (paper.stat().st_size, paper.stat().st_mtime_ns) == before


class FakeEmbedder:
    def __init__(self, ordinal: int = 0) -> None:
        self.ordinal = ordinal
        self.queries: list[str] = []

    def __call__(self, text: str) -> tuple[np.ndarray, int, float]:
        self.queries.append(text)
        vector = np.zeros(3_072, dtype=np.float32)
        offset = self.ordinal * 2
        vector[offset] = 3.0 / 13.0
        vector[offset + 1] = 4.0 / 13.0
        vector[2_048] = 12.0 / 13.0
        return vector, 7, 0.000_000_91


class PhrasingEmbedder:
    """A fake that reads the chunk ordinal off the phrasing: "chunk 2" -> ordinal 2."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def __call__(self, text: str) -> tuple[np.ndarray, int, float]:
        self.queries.append(text)
        return FakeEmbedder(int(text.split()[-1]))(text)


def _built_index(fixture_store: FixtureStore, tmp_path: Path) -> Path:
    index_dir, _ = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID
    )
    return index_dir


def test_int8_profile_has_identical_fixture_semantic_hit_sets(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    from belegwerk_search.index import V4_INT8_PROFILE_ID, requantize_index

    source = _built_index(fixture_store, tmp_path)
    destination = tmp_path / V4_INT8_PROFILE_ID
    requantize_index(source, destination)
    f32 = Index(source, embedder=FakeEmbedder())
    int8 = Index(destination, embedder=FakeEmbedder())
    try:
        for query in ("meaning", "evidence synthesis", "method results"):
            assert {
                hit.chunk_id for hit in f32.search(query, mode="semantic", limit=10)
            } == {hit.chunk_id for hit in int8.search(query, mode="semantic", limit=10)}
    finally:
        f32._close()
        int8._close()


def test_further_phrasings_put_the_first_of_each_first(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    # Two phrasings that each favour another chunk — the German and the English
    # wording of one question, say.  The top of each stands in the first two,
    # the tokens of both are paid, the lexical leg stays on the query alone.
    index = Index(_built_index(fixture_store, tmp_path), embedder=PhrasingEmbedder())
    try:
        first = index.search("chunk 0", mode="semantic", limit=3)
        second = index.search("chunk 1", mode="semantic", limit=3)
        assert first[0].chunk_id != second[0].chunk_id
        assert index._last_query_metrics.input_tokens == 7

        both = index.search("chunk 0", mode="semantic", limit=3, also=["chunk 1"])
        assert {hit.chunk_id for hit in both[:2]} == {
            first[0].chunk_id,
            second[0].chunk_id,
        }
        assert [hit.semantic_rank for hit in both] == [1, 2, 3]
        assert [hit.rank for hit in both] == [1, 2, 3]
        assert both[0].score == 1.0 and both[1].score == 1.0
        assert index._last_query_metrics.input_tokens == 14
        assert index._embedder.queries[-2:] == ["chunk 0", "chunk 1"]

        hybrid = index.search("chunk 0", mode="hybrid", limit=3, also=["chunk 1"])
        assert {hit.chunk_id for hit in hybrid[:2]} == {
            first[0].chunk_id,
            second[0].chunk_id,
        }
        # Blank phrasings are dropped; a query given twice is one phrasing's list twice.
        assert index.search("chunk 0", mode="semantic", limit=3, also=["  "]) == first
        assert index._last_query_metrics.input_tokens == 7
    finally:
        index._close()


def test_public_api_lexical_accessors_and_read_only_connection(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _built_index(fixture_store, tmp_path)
    doc_id = fixture_store.documents["plain"]
    index = open_index(index_dir)

    hits = index.search(
        '"evidence synthesis"', mode="lexical", limit=5, doc_ids=[doc_id]
    )
    assert hits and all(isinstance(hit, Hit) for hit in hits)
    assert hits[0].rank == 1
    assert hits[0].lexical_rank == 1
    assert hits[0].semantic_rank is None
    assert index._last_query_metrics is not None
    assert index._last_query_metrics.input_tokens == 0

    chunk = index.chunk(hits[0].doc_id, hits[0].chunk_id)
    assert isinstance(chunk, Chunk)
    assert (
        chunk.text == index.text(doc_id, chunk.text_start, chunk.text_end)
        or "\n\n" in chunk.text
    )
    self_hit = index.search(chunk.text, mode="lexical", limit=5, doc_ids=[doc_id])
    assert self_hit and self_hit[0].chunk_id == chunk.chunk_id
    document = index.document(doc_id)
    assert isinstance(document, Document)
    assert document.page_count == 3
    assert document.route == "native"
    assert document.recipe_version == "v5-attested-compound-hyphens"
    assert (
        document.source_pdf_sha256
        == hashlib.sha256(document.source_pdf.read_bytes()).hexdigest()
    )
    assert (
        document.source_pdf == fixture_store.root / "documents" / doc_id / "source.pdf"
    )
    bibliography = index.bibliography(doc_id)
    assert bibliography[0]["source"] == "grobid-tei"
    status = index.status()
    assert isinstance(status, Status)
    assert status.documents["indexed"] == 4
    assert status.chunks == 15
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        index._connection.execute("DELETE FROM chunks")


def test_locate_half_open_word_boxes_top_left_geometry_and_read_only_store(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index = open_index(_built_index(fixture_store, tmp_path))
    doc_id = fixture_store.documents["plain"]
    document = index.document(doc_id)
    paper = fixture_store.root / "documents" / doc_id / "paper.sqlite"
    before = (paper.stat().st_size, paper.stat().st_mtime_ns)
    text = index.text(doc_id, 0, document.text_len)
    start = text.index("plain")
    next_word = text.index("evidence", start)

    geometry = index.locate(doc_id, start, next_word)

    assert isinstance(geometry, Geometry)
    assert geometry.pdf_sha256 == document.source_pdf_sha256
    assert geometry.page_count == 3
    assert len(geometry.pages) == 1
    page = geometry.pages[0]
    assert isinstance(page, PageGeometry)
    assert page.page_index == 0 and page.page_label == "1"
    assert (page.width, page.height) == (612.0, 792.0)
    assert len(page.rects) == 1  # end == neighbouring token start stays half-open
    assert page.union == page.rects[0]
    assert page.union[1] < page.height / 2  # tokens already use top-left origin
    assert index.locate(doc_id, start, next_word) == geometry
    assert len(index._token_cache) == 1
    assert (paper.stat().st_size, paper.stat().st_mtime_ns) == before


def test_locate_uses_crop_box_size_when_media_box_differs(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    paper = (
        fixture_store.root
        / "documents"
        / fixture_store.documents["plain"]
        / "paper.sqlite"
    )
    crop = struct.pack("<4d", 0.0, 0.0, 500.0, 700.0)
    with sqlite3.connect(paper) as connection:
        connection.execute(
            "UPDATE structure SET source_crop_box=?, parsed_crop_box=? "
            "WHERE kind='page_frame' AND page_index=0",
            (crop, crop),
        )
        connection.commit()
    index = open_index(_built_index(fixture_store, tmp_path))
    text = index.text(fixture_store.documents["plain"], 0, 100)
    start = text.index("plain")
    geometry = index.locate(
        fixture_store.documents["plain"], start, start + len("plain")
    )
    assert geometry.pages[0].width == 500.0
    assert geometry.pages[0].height == 700.0


def test_render_two_page_pdf_highlights_and_crops_in_crop_box_space(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    doc_id = fixture_store.documents["plain"]
    document_dir = fixture_store.root / "documents" / doc_id
    pdf = pymupdf.open()
    for page_number in range(2):
        page = pdf.new_page(width=200, height=240)
        page.insert_text((20 + page_number * 20, 30), "plain evidence", fontsize=12)
    pdf.save(document_dir / "source.pdf")
    pdf.close()

    paper = document_dir / "paper.sqlite"
    page_frames = []
    for page_index in range(2):
        media = struct.pack("<4d", 0.0, 0.0, 300.0, 300.0)
        crop = struct.pack("<4d", 0.0, 0.0, 200.0, 240.0)
        page_frames.append(
            (
                page_index,
                media,
                crop,
            )
        )
    with sqlite3.connect(paper) as connection:
        connection.execute("DELETE FROM structure WHERE kind='page_frame'")
        connection.executemany(
            "INSERT INTO structure(ordinal,record_id,kind,page_index,source_media_box,"
            "source_crop_box,parsed_media_box,parsed_crop_box,parsed_rotate) "
            "VALUES(?,?,?,?,?,?,?,?,0)",
            [
                (
                    900 + page_index,
                    f"test-frame-{page_index}",
                    "page_frame",
                    page_index,
                    media,
                    crop,
                    media,
                    crop,
                )
                for page_index, media, crop in page_frames
            ],
        )
        connection.execute("DELETE FROM tokens")
        words = ((0, 20.0, 30.0, 50.0, 42.0, 0, 5), (0, 55.0, 30.0, 105.0, 42.0, 6, 8))
        packed = struct.pack("<4sI", b"BWT1", len(words)) + b"".join(
            struct.pack("<I4dII", *word) for word in words
        )
        connection.execute(
            "INSERT INTO tokens VALUES('bwt1-le-f64-u32',?,?)", (len(words), packed)
        )
        connection.commit()

    index = open_index(_built_index(fixture_store, tmp_path))
    rendering = index.render(doc_id, 0, [[20.0, 30.0, 50.0, 42.0]])
    assert isinstance(rendering, Rendering)
    assert rendering.page_index == 0
    assert rendering.page_label == "1"
    assert rendering.clip == [0.0, 0.0, 141.0, 78.0]
    assert (rendering.width_px, rendering.height_px) == (294, 163)
    assert rendering.png.startswith(b"\x89PNG\r\n\x1a\n")
    pixels = pymupdf.Pixmap(rendering.png)
    highlighted = pixels.pixel(
        int((45 - rendering.clip[0]) * 150 / 72),
        int((35 - rendering.clip[1]) * 150 / 72),
    )
    assert highlighted[0] > 200 and highlighted[1] > 200 and highlighted[2] < 220

    full = index.render(doc_id, 1, crop="page")
    assert full.clip == [0.0, 0.0, 200.0, 240.0]
    assert (full.width_px, full.height_px) == (417, 500)
    plain = index.render(doc_id, 1, rects=None, crop="page")
    assert plain.png == full.png


def test_locate_unknown_optional_tokens_and_invalid_ranges(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    doc_id = fixture_store.documents["plain"]
    paper = fixture_store.root / "documents" / doc_id / "paper.sqlite"
    connection = sqlite3.connect(paper)
    connection.execute("DROP TABLE tokens")
    connection.commit()
    connection.close()
    index = open_index(_built_index(fixture_store, tmp_path))

    assert index.locate(doc_id, 0, 10).pages == []
    with pytest.raises(KeyError):
        index.locate("missing", 0, 1)
    with pytest.raises(ValueError):
        index.locate(doc_id, -1, 1)


def test_document_papers_hit_and_chunk_expose_v1_extension_fields(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _built_index(fixture_store, tmp_path)
    doc_id = fixture_store.documents["plain"]
    connection = sqlite3.connect(index_dir / "index.sqlite")
    connection.execute(
        "UPDATE chunks SET flags_json='[\"fixture-flag\"]' WHERE doc_id=?", (doc_id,)
    )
    connection.commit()
    connection.close()
    index = open_index(index_dir)

    hit = index.search(
        '"evidence synthesis"', mode="lexical", limit=1, doc_ids=[doc_id]
    )[0]
    assert hit.flags == ["fixture-flag"]
    assert index.chunk(doc_id, hit.chunk_id).flags == ["fixture-flag"]
    document = index.document(doc_id)
    paper = index.papers(doc_ids=[doc_id])[0]
    assert paper == document
    assert document.source_pdf_sha256
    assert document.route == "native"
    assert document.recipe_version == "v5-attested-compound-hyphens"


@pytest.mark.parametrize(
    "query",
    [
        '"',
        "alpha OR *",
        "\x00",
        "(((('",
        "NEAR(foo)",
        '"unterminated phrase',
        'a"b',
        "-",
        "title:^",
        "{[;]}",
    ],
)
def test_lexical_query_accepts_arbitrary_fts_syntax_as_data(
    fixture_store: FixtureStore, tmp_path: Path, query: str
) -> None:
    index = open_index(_built_index(fixture_store, tmp_path))
    assert isinstance(index.search(query, mode="lexical"), list)


def test_lexical_query_fuzz_never_exposes_fts_syntax(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index = open_index(_built_index(fixture_store, tmp_path))
    alphabet = string.printable + "\x00‘’“”é"
    rng = random.Random(20260821)
    for _ in range(1_000):
        query = "".join(rng.choice(alphabet) for _ in range(rng.randrange(40)))
        assert isinstance(index.search(query, mode="lexical"), list)


def test_safe_match_keeps_decomposed_diacritic_self_hit() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE VIRTUAL TABLE search USING fts5(text, "
        "tokenize='unicode61 remove_diacritics 2')"
    )
    text = "e\u0301vidence"
    connection.execute("INSERT INTO search(text) VALUES(?)", (text,))
    assert (
        connection.execute(
            "SELECT count(*) FROM search WHERE search MATCH ?", (_safe_match(text),)
        ).fetchone()[0]
        == 1
    )


def test_long_lexical_query_keeps_complete_and_match_and_full_bm25(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _built_index(fixture_store, tmp_path)
    doc_id = fixture_store.documents["plain"]
    anchors = [
        "anchorlongone",
        "anchorlongtwo",
        "anchorlongthree",
        "anchorlongfour",
        "anchorlongfive",
    ]
    query = " ".join([*anchors, "extraa", "extrab", "extrac", "extrad"])
    decoy_text = " ".join(anchors * 20)
    database = index_dir / "index.sqlite"
    connection = sqlite3.connect(database)
    connection.create_function("lexical_fold", 1, lexical_fold)
    rows = []
    for number in range(600):
        rows.append(
            (
                doc_id,
                f"long-decoy-{number}",
                number,
                0,
                len(decoy_text),
                decoy_text,
                "body",
                "contract-v3-paragraph-fusion",
                "retrievable",
                "body",
                "body",
                "classifier",
                "docling",
                None,
                "[]",
                "[]",
            )
        )
    rows.append(
        (
            doc_id,
            "long-valid",
            600,
            0,
            len(query),
            query,
            "body",
            "contract-v3-paragraph-fusion",
            "retrievable",
            "body",
            "body",
            "classifier",
            "docling",
            None,
            "[]",
            "[]",
        )
    )
    connection.executemany(
        "INSERT INTO chunks(doc_id,chunk_id,ordinal,text_start,text_end,text,role,"
        "chunking_version,retrieval_role,node_role,scope_label,scope_label_source,"
        "label_source,vector_model,heading_path_json,pages_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    connection.commit()
    valid_rowid = connection.execute(
        "SELECT rowid FROM chunks WHERE doc_id=? AND chunk_id='long-valid'", (doc_id,)
    ).fetchone()[0]
    anchor_match = _safe_match(" ".join(anchors), all_terms=True)
    anchor_top = {
        row[0]
        for row in connection.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
            "ORDER BY bm25(chunks_fts),rowid LIMIT 500",
            (anchor_match,),
        )
    }
    assert valid_rowid not in anchor_top
    full_match = _safe_match(query, all_terms=True)
    expected = connection.execute(
        "SELECT c.chunk_id,-bm25(chunks_fts) FROM chunks_fts "
        "JOIN chunks c ON c.rowid=chunks_fts.rowid "
        "WHERE chunks_fts MATCH ? AND c.doc_id=? "
        "ORDER BY bm25(chunks_fts),c.rowid LIMIT 5",
        (full_match, doc_id),
    ).fetchall()
    connection.close()

    assert [row[0] for row in expected] == ["long-valid"]
    hits = open_index(index_dir).search(
        query, mode="lexical", limit=5, doc_ids=[doc_id], all_terms=True
    )
    assert [hit.chunk_id for hit in hits] == ["long-valid"]
    assert hits[0].score == pytest.approx(expected[0][1])


def test_semantic_filters_and_hybrid_rrf(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _built_index(fixture_store, tmp_path)
    doc_id = fixture_store.documents["plain"]
    embedder = FakeEmbedder(0)
    index = Index(index_dir, embedder=embedder)

    semantic = index.search("meaning", mode="semantic", limit=2, doc_ids=[doc_id])
    assert semantic
    assert {hit.doc_id for hit in semantic} == {doc_id}
    assert semantic[0].semantic_rank == 1
    assert semantic[0].lexical_rank is None
    assert index._last_query_metrics is not None
    assert index._last_query_metrics.input_tokens == 7
    assert index._last_query_metrics.spend_usd == pytest.approx(0.000_000_91)

    item_key = index.document(doc_id).item_key
    assert item_key is not None
    assert index.search("meaning", mode="semantic", item_keys=[item_key], limit=2)
    assert index.search("meaning", mode="semantic", doc_ids=[], limit=2) == []
    hybrid = index.search("evidence synthesis", mode="hybrid", limit=4)
    assert hybrid
    assert [hit.rank for hit in hybrid] == list(range(1, len(hybrid) + 1))
    assert any(
        hit.lexical_rank is not None and hit.semantic_rank is not None for hit in hybrid
    )
    assert embedder.queries == ["meaning", "meaning", "evidence synthesis"]


def test_per_doc_caps_before_top_k_and_preserves_none_order(tmp_path: Path) -> None:
    fixture = create_fixture_store(
        tmp_path / "store", extra_plain=12, dominant_chunks=40
    )
    index_dir = _built_index(fixture, tmp_path)
    query = '"evidence synthesis"'
    index = Index(index_dir, embedder=FakeEmbedder())

    uncapped = index.search(query, mode="lexical", limit=25)
    capped = index.search(query, mode="lexical", limit=25, per_doc=2)
    assert len({hit.doc_id for hit in uncapped}) < 10
    assert len({hit.doc_id for hit in capped}) >= 10
    assert all(
        sum(hit.doc_id == doc_id for hit in capped) <= 2
        for doc_id in {hit.doc_id for hit in capped}
    )
    assert index.search(query, mode="lexical", limit=25, per_doc=None) == uncapped
    for mode in ("semantic", "hybrid"):
        hits = index.search(query, mode=mode, limit=25, per_doc=2)
        assert all(
            sum(hit.doc_id == doc_id for hit in hits) <= 2
            for doc_id in {hit.doc_id for hit in hits}
        )
    with pytest.raises(ValueError, match="per_doc"):
        index.search(query, per_doc=0)


def test_d5_filters_or_search_papers_and_collections(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _built_index(fixture_store, tmp_path)
    doc_id = fixture_store.documents["plain"]
    connection = sqlite3.connect(index_dir / "index.sqlite")
    connection.execute(
        "UPDATE documents SET title='Über Evidence Paper',authors_json=?,year=2024,"
        "collections_json=?,venue='Test Venue',doi='10.1/d5' WHERE doc_id=?",
        (
            '[{"lastName":"Müller","firstName":"Ada"}]',
            '["Über Methods","Shared"]',
            doc_id,
        ),
    )
    connection.commit()
    connection.close()
    index = Index(index_dir, embedder=FakeEmbedder())

    assert index.search("details absent", mode="lexical", section="method")
    assert not index.search(
        "details absent", mode="lexical", section="method", all_terms=True
    )
    assert index.search(
        '"method details" absent',
        mode="lexical",
        collection="ÜBER METH",
        roles=("body",),
    )
    assert not index.search("details", mode="lexical", collection="missing")
    assert not index.search("details", mode="semantic", collection="missing")
    assert index._embedder.queries == []
    assert index.search("details", mode="semantic", collection="über", roles=("body",))
    assert index._embedder.queries == ["details"]

    bibliography = index.search(
        '"first source"', mode="lexical", roles=("bibliography",)
    )
    assert bibliography
    assert not index.search('"first source"', mode="lexical")

    paper = index.papers(author="MÜLL", title="ÜBER", year=(2020, 2025))[0]
    assert paper.doc_id == doc_id
    assert paper.collections == ["Über Methods", "Shared"]
    assert paper.venue == "Test Venue" and paper.doi == "10.1/d5"
    assert paper.chunk_count > 0
    assert index.papers(collection="ÜBER METHODS", doc_ids=[doc_id]) == [paper]
    assert index.papers(author="lastName") == []
    assert ("Über Methods", 1) in index.collections()
    with pytest.raises(ValueError, match="at least one filter"):
        index.papers()


def _prefix_index() -> Index:
    """A tiny in-memory index whose vocabulary makes prefix behaviour visible."""
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.create_function(
        "unicode_casefold", 1, lambda value: str(value or "").casefold()
    )
    connection.executescript(
        "CREATE TABLE documents(doc_id TEXT PRIMARY KEY, item_key TEXT, title TEXT,"
        " collections_json TEXT);"
        "CREATE TABLE chunks(doc_id TEXT, chunk_id TEXT, text TEXT, role TEXT,"
        " heading_path_json TEXT, pages_json TEXT);"
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='chunks',"
        " content_rowid='rowid', tokenize='unicode61 remove_diacritics 2');"
    )
    connection.executemany(
        "INSERT INTO documents VALUES (?,?,?,?)",
        [("one", "K1", "One", '["Shared"]'), ("two", "K2", "Two", "[]")],
    )
    connection.executemany(
        "INSERT INTO chunks VALUES (?,?,?,?,?,?)",
        [
            ("one", "c-foobar", "foobar baz", "body", '["Results"]', "[1]"),
            ("one", "c-foo", "foo alone", "body", "[]", "[1]"),
            ("one", "c-fo", "fo short", "body", "[]", "[1]"),
            ("two", "c-phrase", "foo bar together", "body", "[]", "[2]"),
            ("two", "c-barn", "foo barn together", "body", "[]", "[2]"),
            ("two", "c-other", "unrelated evidence", "body", "[]", "[2]"),
            ("two", "c-biblio", "foothill reference", "bibliography", "[]", "[3]"),
        ],
    )
    connection.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    index = object.__new__(Index)
    index._connection = connection
    index._flags_sql = "'[]'"
    index._last_query_metrics = None
    return index


def _chunk_ids(index: Index, query: str, **kwargs: object) -> set[str]:
    return {hit.chunk_id for hit in index.search(query, mode="lexical", **kwargs)}


def _read(text: str) -> tuple[tuple[str, ...], str | None]:
    parsed = lexical_query(text)
    return parsed.terms, parsed.match


def test_lexical_query_reads_a_trailing_star_as_an_fts5_prefix() -> None:
    assert _read("achiev*") == (("achiev*",), '"achiev"*')
    assert _read("achievement") == (("achievement",), '"achievement"')
    assert _read("fo*") == (("fo",), '"fo"')
    assert _read("a*") == (("a",), '"a"')
    # A `*` inside a word separates it, and the fragment stays one concept: a phrase,
    # not two OR atoms that would each match on their own.
    assert _read("meth*ods") == (('"meth ods"',), '"meth ods"')
    assert _read('"foo bar"*') == (('"foo bar"*',), '"foo bar"*')
    assert _read('"foo bar*"') == (('"foo bar"*',), '"foo bar"*')
    assert _read('"foo* bar"') == (('"foo bar"',), '"foo bar"')
    assert _read('"foo ba"*') == (('"foo ba"',), '"foo ba"')
    assert _read("*") == ((), None)
    assert _read("achiev* study") == (("achiev*", "study"), '"achiev"* OR "study"')
    assert lexical_query("achiev* study", all_terms=True).match == (
        '"achiev"* AND "study"'
    )
    assert _safe_match("achiev*") == '"achiev"*'


def test_term_counts_make_a_zero_term_visible() -> None:
    """Expose unmatched terms when another OR term carries the result set."""

    index = _prefix_index()

    counts = {c.term: c.chunks for c in index.term_counts("foo absent-word")}
    assert counts["foo"] == 3
    assert counts['"absent word"'] == 0

    scoped = {c.term: c.chunks for c in index.term_counts("foo", doc_ids=[])}
    assert scoped == {}

    assert index.term_counts("") == ()


def test_hyphenated_fragment_stays_one_concept() -> None:
    """Keep a hyphenated compound as one phrase rather than separate OR atoms."""

    assert _read("Ich-Stärke") == (('"Ich Stärke"',), '"Ich Stärke"')
    assert _read("Ichstärke Ich-Stärke Ichkraft") == (
        ("Ichstärke", '"Ich Stärke"', "Ichkraft"),
        '"Ichstärke" OR "Ich Stärke" OR "Ichkraft"',
    )
    assert _read("covid-19") == (('"covid 19"',), '"covid 19"')
    assert _read("self-esteem scale") == (
        ('"self esteem"', "scale"),
        '"self esteem" OR "scale"',
    )


def test_lexical_prefix_matches_word_family_under_or_and_and() -> None:
    index = _prefix_index()

    assert _chunk_ids(index, "foo*") == {"c-foobar", "c-foo", "c-phrase", "c-barn"}
    assert _chunk_ids(index, "foo") == {"c-foo", "c-phrase", "c-barn"}
    assert _chunk_ids(index, "fo*") == {"c-fo"}
    assert _chunk_ids(index, "fo*obar") == set()  # "fo" alone is not a hit
    assert _chunk_ids(index, "foobar") == {"c-foobar"}
    assert _chunk_ids(index, '"foo bar"*') == {"c-phrase", "c-barn"}
    assert _chunk_ids(index, '"foo bar"') == {"c-phrase"}

    assert _chunk_ids(index, "foo* unrelated") == {
        "c-foobar",
        "c-foo",
        "c-phrase",
        "c-barn",
        "c-other",
    }
    assert _chunk_ids(index, "foo* alone", all_terms=True) == {"c-foo"}
    assert _chunk_ids(index, "foo* together", all_terms=True) == {"c-phrase", "c-barn"}
    assert _chunk_ids(index, "foo* nowhere", all_terms=True) == set()

    hits = index.search("foo* unrelated", mode="lexical", limit=10)
    assert [hit.rank for hit in hits] == list(range(1, len(hits) + 1))
    assert [hit.lexical_rank for hit in hits] == [hit.rank for hit in hits]
    assert [hit.score for hit in hits] == sorted(
        (hit.score for hit in hits), reverse=True
    )


def test_lexical_prefix_respects_every_filter() -> None:
    index = _prefix_index()

    assert _chunk_ids(index, "foo*", doc_ids=["two"]) == {"c-phrase", "c-barn"}
    assert _chunk_ids(index, "foo*", doc_ids=[]) == set()
    assert _chunk_ids(index, "foo*", item_keys=["K1"]) == {"c-foobar", "c-foo"}
    assert _chunk_ids(index, "foo*", collection="shar") == {"c-foobar", "c-foo"}
    assert _chunk_ids(index, "foo*", section="results") == {"c-foobar"}
    assert _chunk_ids(index, "foot*", roles=("bibliography",)) == {"c-biblio"}
    assert _chunk_ids(index, "foot*") == set()
    capped = index.search("foo*", mode="lexical", limit=10, per_doc=1)
    assert sorted(hit.doc_id for hit in capped) == ["one", "two"]


def test_lexical_prefix_on_a_built_fixture_index(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index = open_index(_built_index(fixture_store, tmp_path))
    doc_id = fixture_store.documents["plain"]
    exact = _chunk_ids(index, "synthesis", limit=10, doc_ids=[doc_id])

    assert exact
    assert _chunk_ids(index, "synthes", limit=10, doc_ids=[doc_id]) == set()
    assert _chunk_ids(index, "synthes*", limit=10, doc_ids=[doc_id]) == exact
    assert _chunk_ids(index, '"evidence synth"*', limit=10, doc_ids=[doc_id]) == exact
    assert _chunk_ids(index, "sy*", limit=10, doc_ids=[doc_id]) == set()
    assert _chunk_ids(index, "synthes*", limit=10, doc_ids=[]) == set()
    assert index.search("synthes*", mode="lexical", limit=10, doc_ids=[doc_id])[
        0
    ].snippet


def test_default_or_uses_full_bm25_ranking(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _built_index(fixture_store, tmp_path)
    connection = sqlite3.connect(index_dir / "index.sqlite")
    connection.create_function("lexical_fold", 1, lexical_fold)
    roles = ("body", "table", "figure", "formula", "footnote", "caption")
    rows = connection.execute(
        f"SELECT rowid FROM chunks WHERE role IN ({','.join('?' for _ in roles)}) "
        "ORDER BY rowid",
        roles,
    ).fetchall()
    assert len(rows) >= 3
    connection.execute(
        f"UPDATE chunks SET text='alpha beta filler' "
        f"WHERE role IN ({','.join('?' for _ in roles)})",
        roles,
    )
    rare_rowid = rows[0][0]
    connection.execute("UPDATE chunks SET text='rareterm' WHERE rowid=?", (rare_rowid,))
    connection.commit()
    raw_first = connection.execute(
        "SELECT rowid FROM chunks_fts "
        'WHERE chunks_fts MATCH \'"alpha" OR "beta" OR "rareterm"\' '
        "ORDER BY bm25(chunks_fts),rowid LIMIT 1"
    ).fetchone()[0]
    connection.close()
    assert raw_first == rare_rowid

    index = open_index(index_dir)
    hit = index.search("alpha beta rareterm", mode="lexical", limit=1)[0]
    assert (
        hit.chunk_id
        == index._connection.execute(
            "SELECT chunk_id FROM chunks WHERE rowid=?", (rare_rowid,)
        ).fetchone()[0]
    )
    assert hit.lexical_rank == 1


def test_multiword_lexical_ranking_reaches_the_last_fixture_document(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _built_index(fixture_store, tmp_path)
    database = index_dir / "index.sqlite"
    connection = sqlite3.connect(database)
    connection.create_function("lexical_fold", 1, lexical_fold)
    roles = ("body", "table", "figure", "formula", "footnote", "caption")
    last_document = connection.execute(
        "SELECT d.doc_id FROM documents d JOIN chunks c ON c.doc_id=d.doc_id "
        f"WHERE c.role IN ({','.join('?' for _ in roles)}) "
        "GROUP BY d.doc_id ORDER BY d.rowid DESC LIMIT 1",
        roles,
    ).fetchone()[0]
    target_rowid, target_chunk_id = connection.execute(
        f"SELECT rowid,chunk_id FROM chunks WHERE doc_id=? "
        f"AND role IN ({','.join('?' for _ in roles)}) ORDER BY rowid DESC LIMIT 1",
        (last_document, *roles),
    ).fetchone()
    connection.execute(
        f"UPDATE chunks SET text='alpha beta commonplace' "
        f"WHERE role IN ({','.join('?' for _ in roles)})",
        roles,
    )
    connection.execute(
        "UPDATE chunks SET text='needlephrase alpha beta' WHERE rowid=?",
        (target_rowid,),
    )
    connection.commit()
    connection.close()

    hit = open_index(index_dir).search(
        "needlephrase alpha beta", mode="lexical", limit=1
    )[0]
    assert hit.doc_id == last_document
    assert hit.chunk_id == target_chunk_id


def test_default_or_rescues_strict_phrase_match_outside_bounded_part_lists(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _built_index(fixture_store, tmp_path)
    doc_id = fixture_store.documents["plain"]
    database = index_dir / "index.sqlite"
    connection = sqlite3.connect(database)
    connection.create_function("lexical_fold", 1, lexical_fold)

    def row(chunk_id: str, ordinal: int, text: str) -> tuple[object, ...]:
        return (
            doc_id,
            chunk_id,
            ordinal,
            0,
            len(text),
            text,
            "body",
            "contract-v3-paragraph-fusion",
            "retrievable",
            "body",
            "body",
            "classifier",
            "docling",
            None,
            "[]",
            "[]",
        )

    rows = [
        row(f"phrase-decoy-{number}", number, "cafe society filler")
        for number in range(70)
    ]
    rows.extend(
        row(f"term-decoy-{number}", 70 + number, "evidence filler")
        for number in range(70)
    )
    rows.append(row("strict-valid", 140, "Café society evidence"))
    connection.executemany(
        "INSERT INTO chunks(doc_id,chunk_id,ordinal,text_start,text_end,text,role,"
        "chunking_version,retrieval_role,node_role,scope_label,scope_label_source,"
        "label_source,vector_model,heading_path_json,pages_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    connection.commit()
    connection.close()

    hits = open_index(index_dir).search(
        '"cafe\u0301 society" evidence', mode="lexical", limit=1, doc_ids=[doc_id]
    )
    assert [hit.chunk_id for hit in hits] == ["strict-valid"]


def test_status_uses_meta_without_table_scans_and_refresh_recounts(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index = open_index(_built_index(fixture_store, tmp_path))
    statements: list[str] = []
    index._connection.set_trace_callback(statements.append)
    cached = index.status()
    assert cached.chunks == 15
    assert not any(
        " FROM CHUNKS" in sql.upper() or " FROM DOCUMENTS" in sql.upper()
        for sql in statements
    )
    statements.clear()
    refreshed = index.status(refresh=True)
    assert refreshed == cached
    assert any(" FROM CHUNKS" in sql.upper() for sql in statements)


def test_find_quote_exact_then_normalized_with_original_offsets_and_pages(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _built_index(fixture_store, tmp_path)
    doc_id = fixture_store.documents["plain"]
    database = index_dir / "index.sqlite"
    connection = sqlite3.connect(database)
    original = (
        connection.execute("SELECT text FROM documents WHERE doc_id=?", (doc_id,))
        .fetchone()[0]
        .decode("utf-8")
    )
    altered = (
        original.replace(
            "Method details span", "Mëthod de-\ntails\u00ad   span", 1
        ).replace("References", "“References”", 1)
        + "\n\nA ﬃle\u00a0uses ﬂow."
    )
    connection.execute(
        "UPDATE documents SET text=?, text_len=? WHERE doc_id=?",
        (altered.encode("utf-8"), len(altered), doc_id),
    )
    connection.commit()
    connection.close()

    index = open_index(index_dir)
    exact = index.find_quote(doc_id, "Methods")
    assert exact and all(isinstance(match, Locator) for match in exact)
    assert all(match.exact for match in exact)
    normalized = index.find_quote(doc_id, "Method details span")
    assert len(normalized) == 1
    assert normalized[0].exact is False
    assert normalized[0].pages
    assert altered[normalized[0].text_start : normalized[0].text_end].startswith(
        "Mëthod de-\ntails"
    )
    quoted = index.find_quote(doc_id, '"References"')
    assert len(quoted) == 1 and quoted[0].exact is False
    assert altered[quoted[0].text_start : quoted[0].text_end] == "“References”"
    ligatures = index.find_quote(doc_id, "A ffile uses flow.")
    assert len(ligatures) == 1 and ligatures[0].exact is False


def test_api_missing_rows_ranges_and_modes(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index = open_index(_built_index(fixture_store, tmp_path))
    with pytest.raises(KeyError):
        index.document("missing")
    with pytest.raises(KeyError):
        index.chunk("missing", "missing")
    with pytest.raises(KeyError):
        index.bibliography("missing")
    with pytest.raises(ValueError):
        index.text(fixture_store.documents["plain"], -1, 2)
    with pytest.raises(ValueError):
        index.search("query", mode="unsupported")
    with pytest.raises(ValueError):
        index.search("query", limit=0)


def test_chunk_accepts_unique_prefix_and_rejects_short_or_ambiguous(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index = open_index(_built_index(fixture_store, tmp_path))
    hits = index.search('"evidence synthesis"', mode="lexical", limit=1)
    full = index.chunk(hits[0].doc_id, hits[0].chunk_id)
    assert index.chunk(full.doc_id, full.chunk_id[:12]).chunk_id == full.chunk_id
    with pytest.raises(KeyError):
        index.chunk(full.doc_id, full.chunk_id[:5])
    with pytest.raises(KeyError):
        index.chunk(full.doc_id, "ffffffffffff")


def test_fixture_store_locate_known_geometry(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index = open_index(_built_index(fixture_store, tmp_path))
    doc_id = fixture_store.documents["plain"]

    first = index.locate(doc_id, 0, len("plain evidence"))
    assert [page.page_index for page in first.pages] == [0]
    assert first.pages[0].union == pytest.approx([20.0, 32.0, 136.0, 42.0])
    second = index.locate(
        doc_id, len("plain evidence "), len("plain evidence synthesis")
    )
    assert [page.page_index for page in second.pages] == [0]
    assert second.pages[0].union == pytest.approx([156.0, 32.0, 210.0, 42.0])


def _twin_words(seed: int, count: int) -> list[str]:
    generator = random.Random(seed)
    return [f"w{generator.randrange(400)}" for _ in range(count)]


def _twin_index(rows: list[tuple[str, str, int | None, str, list[str], str]]) -> Index:
    """A fake index over a documents table alone — twins() reads nothing else."""
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE documents(doc_id TEXT PRIMARY KEY, title TEXT, year INTEGER, "
        "doi TEXT, collections_json TEXT, text_len INTEGER, authors_json TEXT, "
        "text BLOB)"
    )
    connection.executemany(
        "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?)",
        [
            (
                doc_id,
                title,
                year,
                doi,
                json.dumps(["fixture"]),
                len(text),
                json.dumps([{"lastName": name, "firstName": "A."} for name in authors]),
                text.encode("utf-8"),
            )
            for doc_id, title, year, doi, authors, text in rows
        ],
    )
    index = object.__new__(Index)
    index._connection = connection
    index._gram_cache = OrderedDict()
    return index


def test_twins_pair_same_work_and_reject_length_and_author_mismatches() -> None:
    words = _twin_words(1, 600)
    first_edition = " ".join(words)
    revised = list(words)
    for position in (100, 300, 500):
        revised[position] = "typography"
    second_edition = " ".join(revised) + "\n"
    index = _twin_index(
        [
            (
                "a2012",
                "Kapitel 17: Der Beispielmesswert",
                2012,
                "",
                ["Exampleauthor"],
                first_edition,
            ),
            (
                "a2020",
                "kapitel 17:  Der Beispielmesswert.",
                2020,
                "10.1000/example",
                ["Exampleauthor", "Editor"],
                second_edition,
            ),
            (
                "short",
                "Kapitel 2: Was zeigt die Beispielmessung?",
                2012,
                "",
                ["Exampleauthor"],
                " ".join(words[:250]),
            ),
            (
                "long",
                "Kapitel 2: Was zeigt die Beispielmessung?",
                2020,
                "10.1000/w",
                ["Exampleauthor"],
                " ".join(words),
            ),
            (
                "book",
                "Instruments in a Fictional Laboratory",
                2002,
                "",
                ["Inventor"],
                " ".join(_twin_words(2, 600)),
            ),
            (
                "review",
                "Instruments in a Fictional Laboratory",
                2003,
                "",
                ["Reviewer"],
                " ".join(_twin_words(3, 600)),
            ),
            (
                "alone",
                "A Paper Without A Twin",
                2019,
                "",
                ["Solo"],
                " ".join(_twin_words(4, 600)),
            ),
        ]
    )

    twins = index.twins("a2012")
    assert [twin.doc_id for twin in twins] == ["a2020"]
    assert twins[0].year == 2020
    assert twins[0].doi == "10.1000/example"
    assert twins[0].collections == ["fixture"]
    assert twins[0].text_len == len(second_edition)
    assert 0.9 < twins[0].containment < 1.0
    assert twins[0].edition_of_record is True

    back = index.twins("a2020")
    assert [twin.doc_id for twin in back] == ["a2012"]
    assert back[0].edition_of_record is False
    assert 0.9 < back[0].containment < 1.0

    assert index.twins("short") == []
    assert index.twins("long") == []
    assert index.twins("book") == []
    assert index.twins("review") == []
    assert index.twins("alone") == []
    with pytest.raises(KeyError):
        index.twins("missing")


def test_twins_edition_of_record_prefers_doi_then_year_then_length() -> None:
    text = " ".join(_twin_words(5, 400))
    doi_index = _twin_index(
        [
            ("older_doi", "Measurement", 2012, "10.1000/x", ["Exampleauthor"], text),
            ("newer_plain", "Measurement", 2020, "", ["Exampleauthor"], text),
        ]
    )
    assert [
        (twin.doc_id, twin.edition_of_record) for twin in doi_index.twins("newer_plain")
    ] == [("older_doi", True)]
    assert [
        (twin.doc_id, twin.edition_of_record) for twin in doi_index.twins("older_doi")
    ] == [("newer_plain", False)]

    year_index = _twin_index(
        [
            ("old", "Measurement", 2012, "", ["Exampleauthor"], text),
            ("new", "Measurement", 2020, "", ["Exampleauthor"], text),
        ]
    )
    assert year_index.twins("old")[0].edition_of_record is True
    assert year_index.twins("new")[0].edition_of_record is False

    length_index = _twin_index(
        [
            ("shorter", "Measurement", 2020, "", ["Exampleauthor"], text),
            (
                "longer",
                "Measurement",
                2020,
                "",
                ["Exampleauthor"],
                text + " " + " ".join(_twin_words(6, 20)),
            ),
        ]
    )
    assert length_index.twins("shorter")[0].edition_of_record is True
    assert length_index.twins("longer")[0].edition_of_record is False

    tie_index = _twin_index(
        [
            ("bbb", "Measurement", 2020, "", ["Exampleauthor"], text),
            ("aaa", "Measurement", 2020, "", ["Exampleauthor"], text),
        ]
    )
    assert tie_index.twins("bbb")[0].edition_of_record is True
    assert tie_index.twins("aaa")[0].edition_of_record is False


def test_twins_cache_the_gram_set_per_document(monkeypatch: pytest.MonkeyPatch) -> None:
    text = " ".join(_twin_words(7, 400))
    index = _twin_index(
        [
            ("one", "Measurement", 2012, "", ["Exampleauthor"], text),
            ("two", "Measurement", 2020, "10.1000/y", ["Exampleauthor"], text),
        ]
    )
    calls: list[str] = []
    original = search_api._grams
    monkeypatch.setattr(
        search_api, "_grams", lambda value: calls.append(value[:8]) or original(value)
    )

    assert index.twins("one")[0].containment == pytest.approx(1.0)
    assert len(calls) == 2
    assert index.twins("one")[0].containment == pytest.approx(1.0)
    assert len(calls) == 2


def test_twins_invented_edition_pair_smoke() -> None:
    words = _twin_words(8, 600)
    revised = list(words)
    for position in range(20, 600, 30):
        revised[position] = "v" + revised[position][1:]
    index = _twin_index(
        [
            (
                "first",
                "Invented Measurements",
                2012,
                "",
                ["Exampleauthor"],
                " ".join(words),
            ),
            (
                "revised",
                "Invented Measurements",
                2020,
                "10.1000/example",
                ["Exampleauthor"],
                " ".join(revised),
            ),
            (
                "short",
                "Expanded Example",
                2012,
                "",
                ["Exampleauthor"],
                " ".join(words[:250]),
            ),
            ("long", "Expanded Example", 2020, "", ["Exampleauthor"], " ".join(words)),
        ]
    )
    started = time.perf_counter()
    twins = index.twins("first")
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"twins wall_ms={elapsed_ms:.1f} count={len(twins)}")
    assert [twin.doc_id for twin in twins] == ["revised"]
    assert twins[0].year == 2020
    assert twins[0].doi
    assert twins[0].edition_of_record is True
    assert 0.7 < twins[0].containment < 0.8
    assert elapsed_ms <= 300
    assert index.twins("short") == []
    assert index.twins("long") == []
