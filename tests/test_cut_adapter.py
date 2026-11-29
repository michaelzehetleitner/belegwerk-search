from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from belegwerk_cutter import CUTTER_ID

import belegwerk_search.index as index_module
from belegwerk_search.build.cut_adapter import (
    chunk_id,
    cut_paper,
    normalisation_counts,
    preview,
    to_cut_input,
)
from belegwerk_search.cli import run
from belegwerk_search.index import PROFILE_ID, V4_PROFILE_ID, build_index, connect_index
from belegwerk_search.store import (
    BibliographyEntry,
    RoleRange,
    TableRecord,
    locate_paper,
    open_store,
    read_paper,
)

from .fixture_store import FixtureStore


def _paper(fixture: FixtureStore, name: str = "plain"):
    store = open_store(fixture.root)
    location = locate_paper(store, fixture.documents[name])
    return location, read_paper(location, legacy=False)


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


def test_adapter_maps_every_contract_a_face_and_pdf_outline(
    fixture_store: FixtureStore,
) -> None:
    location, paper = _paper(fixture_store)
    inp = to_cut_input(paper, location.directory / "source.pdf")

    assert inp.doc_id == paper.doc_id and inp.text == paper.text
    assert {unit.label for unit in inp.units} >= {
        "paragraph",
        "list_item",
        "title",
    }
    assert any(heading.source == "docling" for heading in inp.headings)
    assert any(
        heading.source == "pdf_outline"
        and heading.text == "plain evidence synthesis"
        and heading.level == 1
        and heading.page == 0
        for heading in inp.headings
    )
    assert inp.tables[0].serialisation == "Table 1.\nRow: Values; 10; 20"
    assert inp.pages[0].media_box == (0.0, 0.0, 612.0, 792.0)
    assert inp.words[0].text_length == len("plain")
    assert len(inp.bibliography) == 2 and len(inp.citations) == 2


def test_adapter_normalises_ranges_into_the_contract_a_partition(
    fixture_store: FixtureStore,
) -> None:
    location, paper = _paper(fixture_store)
    paper = replace(
        paper,
        text="x" * 100,
        roles=(
            RoleRange(0, 20, (0,), "text", "docling"),
            RoleRange(5, 15, (0,), "caption", "docling"),
            RoleRange(10, 30, (0,), "list_item", "docling"),
            RoleRange(30, 100, (0,), "section_header", "docling"),
        ),
        bibliography=(
            BibliographyEntry(
                "b1", "grobid-tei", 40, 60, None, None, None, None, None, None, "{}"
            ),
            BibliographyEntry(
                "b2", "grobid-tei", 50, 70, None, None, None, None, None, None, "{}"
            ),
        ),
        tables=(TableRecord(45, 55, "table", None, 0),),
        headings=(),
        citations=(),
        words=(),
    )

    inp = to_cut_input(paper, location.directory / "source.pdf")
    cut_result = cut_paper(paper, location.directory / "source.pdf")

    assert [(unit.start, unit.end, unit.label) for unit in inp.units] == [
        (0, 20, "paragraph"),
        (20, 30, "list_item"),
        (30, 45, "title"),
        (55, 60, "title"),
        (70, 100, "title"),
    ]
    assert [(entry.start, entry.end) for entry in inp.bibliography] == [
        (60, 70),
    ]
    assert cut_result.normalisation_counts == {
        "dropped_contained": 1,
        "clipped_partial": 1,
        "clipped_bibliography": 2,
        "clipped_table": 0,
        "clipped_by_table": 2,
        "outline_unreadable": 0,
    }


def test_table_regions_are_swept_before_reaching_cutter(
    fixture_store: FixtureStore,
) -> None:
    location, paper = _paper(fixture_store)
    paper = replace(
        paper,
        bibliography=(),
        tables=(
            TableRecord(45, 55, "first", None, 0),
            TableRecord(47, 50, "contained", None, 0),
            TableRecord(50, 65, "partial", None, 0),
        ),
    )

    inp = to_cut_input(paper, location.directory / "source.pdf")

    assert [(table.start, table.end) for table in inp.tables] == [(45, 55), (55, 65)]
    assert normalisation_counts(paper)["clipped_table"] == 2


def test_cut_override_text_and_chunk_id_follow_dispatch_formula(
    fixture_store: FixtureStore,
) -> None:
    location, paper = _paper(fixture_store)
    result = cut_paper(paper, location.directory / "source.pdf")
    ordinal, override = next(
        (ordinal, chunk)
        for ordinal, chunk in enumerate(result.chunks)
        if chunk.text is not None
    )
    inner = hashlib.sha256(override.text.encode()).hexdigest()
    expected = hashlib.sha256(
        f"{CUTTER_ID}|{paper.doc_id}|{ordinal}|{override.ranges}|{inner}".encode()
    ).hexdigest()

    assert override.text == "Table 1.\nRow: Values; 10; 20"
    assert "table_statements" in override.flags
    assert chunk_id(paper.doc_id, ordinal, override, CUTTER_ID) == expected
    assert chunk_id(paper.doc_id, ordinal + 1, override, CUTTER_ID) != expected
    payload = preview(paper, result)
    assert payload["receipt"]["counts"]["crossings"] == 0
    assert set(payload["normalisation"]) == {
        "dropped_contained",
        "clipped_partial",
        "clipped_bibliography",
        "clipped_table",
        "clipped_by_table",
        "outline_unreadable",
    }
    assert any(row.get("override_text") == override.text for row in payload["chunks"])


def test_cut_preview_is_read_only_and_prints_every_chunk(
    fixture_store: FixtureStore, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _snapshot(fixture_store.root)
    doc_id = fixture_store.documents["plain"]
    assert (
        run(
            [
                "cut-preview",
                "--store",
                str(fixture_store.root),
                "--doc",
                doc_id,
                "--cutter",
                "v4",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    location, paper = _paper(fixture_store)
    result = cut_paper(paper, location.directory / "source.pdf")
    assert len(payload["chunks"]) == len(result.chunks)
    assert payload["receipt"]["cutter_id"] == CUTTER_ID
    assert _snapshot(fixture_store.root) == before

    assert (
        run(
            [
                "cut-preview",
                "--store",
                str(fixture_store.root),
                "--doc",
                doc_id,
                "--cutter",
                "v4",
            ]
        )
        == 0
    )
    assert "Normalisation {" in capsys.readouterr().out


def test_unreadable_pdf_outline_is_counted_not_failed(
    fixture_store: FixtureStore, capsys: pytest.CaptureFixture[str]
) -> None:
    doc_id = fixture_store.documents["plain"]
    source_pdf = fixture_store.root / "documents" / doc_id / "source.pdf"
    source_pdf.unlink()
    before = _snapshot(fixture_store.root)

    assert (
        run(
            [
                "cut-preview",
                "--store",
                str(fixture_store.root),
                "--doc",
                doc_id,
                "--cutter",
                "v4",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["normalisation"]["outline_unreadable"] == 1
    assert _snapshot(fixture_store.root) == before


def test_v4_build_is_isolated_cut_only_and_stores_flags_and_overrides(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    store = open_store(fixture_store.root)
    legacy_dir, _ = build_index(store, tmp_path, PROFILE_ID)
    legacy_before = _snapshot(legacy_dir)
    index_dir, report = build_index(store, tmp_path, "v4", no_embed=True)

    assert index_dir.name == V4_PROFILE_ID and index_dir != legacy_dir
    assert report.papers_failed == 0 and report.vectors_written == 0
    assert report.receipt_counts["crossings"] == 0
    assert report.receipt_counts["heading_inside_atomic"] == 0
    assert report.normalisation_counts == {
        "dropped_contained": 0,
        "clipped_partial": 0,
        "clipped_bibliography": 10,
        "clipped_table": 0,
        "clipped_by_table": 5,
        "outline_unreadable": 0,
    }
    assert report.outline_sources == {"pdf_outline": 4, "none": 2}
    assert _snapshot(legacy_dir) == legacy_before
    connection = connect_index(index_dir, read_only=True)
    try:
        assert connection.execute("SELECT count(*) FROM vectors").fetchone()[0] == 0
        assert (
            connection.execute(
                "SELECT count(*) FROM documents WHERE state='lexical_only'"
            ).fetchone()[0]
            == 6
        )
        row = connection.execute(
            "SELECT text,ranges_json,flags_json FROM chunks "
            "WHERE flags_json LIKE '%table_statements%' LIMIT 1"
        ).fetchone()
        assert row[0] == "Table 1.\nRow: Values; 10; 20"
        assert json.loads(row[1]) and "table_statements" in json.loads(row[2])
    finally:
        connection.close()


def test_degraded_chunk_flags_are_stored_and_aggregated(
    fixture_store: FixtureStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = open_store(fixture_store.root)
    doc_id = fixture_store.documents["plain"]
    original = index_module.cut_paper

    def degrade_plain(paper, source_pdf, domain="research"):
        paper_cut = original(paper, source_pdf, domain)
        if paper.doc_id != doc_id:
            return paper_cut
        first = replace(
            paper_cut.chunks[0],
            flags=(*paper_cut.chunks[0].flags, "degraded:crossing"),
        )
        return replace(
            paper_cut,
            result=replace(paper_cut.result, chunks=(first, *paper_cut.chunks[1:])),
        )

    monkeypatch.setattr(index_module, "cut_paper", degrade_plain)
    index_dir, report = build_index(
        store,
        tmp_path,
        "v4",
        only_doc_ids={doc_id},
        no_embed=True,
    )

    assert report.papers_failed == 0
    assert report.degradation_counts == {"degraded:crossing": 1}
    connection = connect_index(index_dir, read_only=True)
    try:
        flags = connection.execute(
            "SELECT flags_json FROM chunks WHERE flags_json LIKE '%degraded:crossing%'"
        ).fetchone()[0]
        assert "degraded:crossing" in json.loads(flags)
    finally:
        connection.close()


@pytest.mark.parametrize("crossings", [1, None])
def test_v4_requires_an_explicit_zero_crossings_receipt(
    fixture_store: FixtureStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    crossings: int | None,
) -> None:
    store = open_store(fixture_store.root)
    doc_id = fixture_store.documents["plain"]
    original = index_module.cut_paper

    def invalid_receipt(paper, source_pdf, domain="research"):
        paper_cut = original(paper, source_pdf, domain)
        if paper.doc_id != doc_id:
            return paper_cut
        counts = dict(paper_cut.receipt.counts)
        if crossings is None:
            del counts["crossings"]
        else:
            counts["crossings"] = crossings
        receipt = replace(paper_cut.receipt, counts=counts)
        return replace(paper_cut, result=replace(paper_cut.result, receipt=receipt))

    monkeypatch.setattr(index_module, "cut_paper", invalid_receipt)
    index_dir, report = build_index(
        store,
        tmp_path,
        "v4",
        only_doc_ids={doc_id},
        no_embed=True,
    )

    assert report.papers_failed == 1
    connection = connect_index(index_dir, read_only=True)
    try:
        error = connection.execute(
            "SELECT error FROM documents WHERE doc_id=?", (doc_id,)
        ).fetchone()[0]
        assert error.startswith("KeyError:" if crossings is None else "ValueError:")
    finally:
        connection.close()


def test_v4_requires_no_embed_and_valueerror_is_a_failure_row(
    fixture_store: FixtureStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = open_store(fixture_store.root)
    with pytest.raises(ValueError, match="requires --no-embed"):
        build_index(store, tmp_path / "refused", "v4")
    assert not (tmp_path / "refused" / store.store_instance_id).exists()

    original = index_module.cut_paper

    def fail_plain(paper, source_pdf, domain="research"):
        if paper.doc_id == fixture_store.documents["plain"]:
            raise ValueError("fixture cutter failure")
        return original(paper, source_pdf, domain)

    monkeypatch.setattr(index_module, "cut_paper", fail_plain)
    index_dir, report = build_index(store, tmp_path / "failures", "v4", no_embed=True)
    assert report.papers_failed == 1
    connection = connect_index(index_dir, read_only=True)
    try:
        row = connection.execute(
            "SELECT state,error FROM documents WHERE doc_id=?",
            (fixture_store.documents["plain"],),
        ).fetchone()
        assert row[0] == "failed"
        assert row[1] == "ValueError: fixture cutter failure"
    finally:
        connection.close()
