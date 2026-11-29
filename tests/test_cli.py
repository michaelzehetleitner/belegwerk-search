from __future__ import annotations

import json
from pathlib import Path

from belegwerk_search.cli import run
from belegwerk_search.index import PROFILE_ID, V4_INT8_PROFILE_ID

from .fixture_store import FixtureStore
from .test_metadata import _create_zotero_copy


def test_cli_build_status_remove_and_add(
    fixture_store: FixtureStore, tmp_path: Path, capsys
) -> None:
    root = tmp_path / "indexes"
    zotero = tmp_path / "zotero-copy.sqlite"
    _create_zotero_copy(zotero)
    common = [
        "--store",
        str(fixture_store.root),
        "--index",
        str(root),
        "--profile",
        PROFILE_ID,
    ]
    assert run(["build", *common, "--zotero-sqlite", str(zotero)]) == 0
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["metadata_filled"] >= 1 and report["metadata_missing"] == 0
    assert not (root / PROFILE_ID / "zotero-snapshot.sqlite").exists()

    assert (
        run(
            [
                "status",
                "--store",
                str(fixture_store.root),
                "--index",
                str(root),
                "--json",
            ]
        )
        == 0
    )
    status = json.loads(capsys.readouterr().out)
    assert status["documents"]["indexed"] == 4
    assert status["spend_eur"] == 0

    doc_id = fixture_store.documents["plain"]
    assert run(["remove", *common, "--doc", doc_id]) == 0
    capsys.readouterr()
    assert run(["add", *common, "--doc", doc_id, "--zotero-sqlite", str(zotero)]) == 0
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["operation"] == "add"
    assert report["papers_indexed"] == 1


def test_cli_parallel_workers_use_single_writer(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    zotero = tmp_path / "zotero-copy.sqlite"
    _create_zotero_copy(zotero)
    assert (
        run(
            [
                "build",
                "--store",
                str(fixture_store.root),
                "--index",
                str(tmp_path / "indexes"),
                "--profile",
                PROFILE_ID,
                "--workers",
                "2",
                "--zotero-sqlite",
                str(zotero),
            ]
        )
        == 0
    )


def test_cli_requantize_reports_zero_spend(
    fixture_store: FixtureStore, tmp_path: Path, capsys
) -> None:
    source = tmp_path / "source"
    zotero = tmp_path / "zotero-copy.sqlite"
    _create_zotero_copy(zotero)
    assert (
        run(
            [
                "build",
                "--store",
                str(fixture_store.root),
                "--index",
                str(source),
                "--profile",
                PROFILE_ID,
                "--zotero-sqlite",
                str(zotero),
            ]
        )
        == 0
    )
    source_dir = source / "synthetic-contract-a" / PROFILE_ID
    destination = tmp_path / V4_INT8_PROFILE_ID
    assert run(["requantize", "--from", str(source_dir), "--to", str(destination)]) == 0
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert report["operation"] == "requantize"
    assert report["spend_eur"] == 0.0


def test_cli_build_refuses_to_leave_metadata_unfilled(
    fixture_store: FixtureStore, tmp_path: Path, capsys, monkeypatch
) -> None:
    monkeypatch.setenv("BW_ZOTERO_SQLITE", "")
    root = tmp_path / "indexes"
    common = ["--store", str(fixture_store.root), "--index", str(root)]
    assert run(["build", *common]) == 2
    captured = capsys.readouterr()
    report = json.loads(captured.out.splitlines()[-1])
    assert report["metadata_missing"] >= 1
    assert "no Zotero metadata" in captured.err
