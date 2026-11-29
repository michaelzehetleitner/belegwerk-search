"""The word index's sameness rule: Unicode compatibility equivalence (NFKC).

A PDF may deliver "fi" as the ligature character U+FB01. The stored text keeps it;
the word index, the query words and the quote check treat it as the letters f and i.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from belegwerk_search import open_index
from belegwerk_search.documents import _normalize
from belegwerk_search.index import PROFILE_ID, build_index, connect_index
from belegwerk_search.query import _tokens
from belegwerk_search.store import open_store

from .fixture_store import FixtureStore

LIGATURE_TEXT = "A signiﬁcant eﬀect was classiﬁed in the ﬁeld."
_UNFOLDED_TRIGGERS = """
DROP TRIGGER chunks_ai; DROP TRIGGER chunks_ad; DROP TRIGGER chunks_au;
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', old.rowid, old.text);
END;
CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', old.rowid, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
DELETE FROM meta WHERE key='lexical_fold';
INSERT INTO chunks_fts(chunks_fts) VALUES('delete-all');
INSERT INTO chunks_fts(rowid, text) SELECT rowid, text FROM chunks;
"""


def _index(fixture_store: FixtureStore, tmp_path: Path) -> Path:
    index_dir, _ = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", PROFILE_ID
    )
    return index_dir


def _lexical_chunk_ids(index_dir: Path, query: str, doc_id: str) -> set[str]:
    index = open_index(index_dir)
    try:
        hits = index.search(query, mode="lexical", limit=20, doc_ids=[doc_id])
        return {hit.chunk_id for hit in hits}
    finally:
        index._close()


def _put_ligature_text(index_dir: Path, doc_id: str, *, folded: bool) -> str:
    """Give one chunk ligature text; return its chunk id."""
    if folded:
        connection = connect_index(index_dir)
    else:
        connection = sqlite3.connect(index_dir / "index.sqlite")
        connection.executescript(_UNFOLDED_TRIGGERS)
    rowid, chunk_id = connection.execute(
        "SELECT rowid, chunk_id FROM chunks WHERE doc_id=? ORDER BY ordinal LIMIT 1",
        (doc_id,),
    ).fetchone()
    connection.execute("UPDATE chunks SET text=? WHERE rowid=?", (LIGATURE_TEXT, rowid))
    connection.commit()
    connection.close()
    return chunk_id


def test_query_words_fold_compatibility_forms() -> None:
    assert _tokens("signiﬁcant") == ("significant",)
    assert _tokens("eﬀect \U0001d465 x²") == ("effect", "x", "x2")


def test_word_index_finds_ligature_text_by_plain_and_ligature_words(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _index(fixture_store, tmp_path)
    doc_id = fixture_store.documents["plain"]
    chunk_id = _put_ligature_text(index_dir, doc_id, folded=True)

    for query in ("significant", "effect", "classified", "field", "signiﬁcant"):
        assert chunk_id in _lexical_chunk_ids(index_dir, query, doc_id), query
    index = open_index(index_dir)
    try:  # the stored text stays as the PDF delivered it
        assert index.chunk(doc_id, chunk_id).text == LIGATURE_TEXT
    finally:
        index._close()


def test_index_built_before_the_fold_is_refilled_once(
    fixture_store: FixtureStore, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index_dir = _index(fixture_store, tmp_path)
    doc_id = fixture_store.documents["plain"]
    chunk_id = _put_ligature_text(index_dir, doc_id, folded=False)
    assert chunk_id not in _lexical_chunk_ids(index_dir, "significant", doc_id)
    capsys.readouterr()

    connect_index(index_dir, create=True, profile_id=PROFILE_ID).close()

    assert "word index fold:" in capsys.readouterr().err
    assert chunk_id in _lexical_chunk_ids(index_dir, "significant", doc_id)
    assert _lexical_chunk_ids(index_dir, "searchable", doc_id) - {chunk_id}
    connection = sqlite3.connect(index_dir / "index.sqlite")
    meta = dict(connection.execute("SELECT key, value FROM meta"))
    triggers = [
        row[0]
        for row in connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='trigger' AND name LIKE 'chunks_a_'"
        )
    ]
    connection.close()
    assert meta["lexical_fold"] == "nfkc"
    assert len(triggers) == 3 and all("lexical_fold" in sql for sql in triggers)
    connect_index(index_dir, create=True, profile_id=PROFILE_ID).close()
    assert "word index fold:" not in capsys.readouterr().err  # only once


def test_non_text_updates_need_no_fold_function(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _index(fixture_store, tmp_path)
    connection = sqlite3.connect(index_dir / "index.sqlite")  # no lexical_fold here
    connection.execute("UPDATE chunks SET vector_model='fictional' WHERE rowid=1")
    connection.commit()
    with pytest.raises(sqlite3.OperationalError, match="lexical_fold"):
        connection.execute("UPDATE chunks SET text='changed' WHERE rowid=1")
    connection.close()


def test_quote_check_folds_compatibility_forms_and_maps_back() -> None:
    text = "the signiﬁcant x² … end"
    normalized, starts, ends = _normalize(text)
    assert normalized == "the significant x2 ... end"
    f_at = normalized.index("fi")
    assert starts[f_at] == starts[f_at + 1] == text.index("ﬁ")
    assert ends[f_at + 1] == text.index("ﬁ") + 1
