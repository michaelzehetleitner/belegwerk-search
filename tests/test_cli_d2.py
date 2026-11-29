from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from belegwerk_search import cli
from belegwerk_search.metadata import MetadataImportReport


@dataclass(frozen=True)
class _Hit:
    doc_id: str = "zot_alpha"
    chunk_id: str = "chunk-1"
    score: float = 0.25
    rank: int = 1
    lexical_rank: int | None = 2
    semantic_rank: int | None = 1
    snippet: str = "safe search text"
    pages: tuple[int, ...] = (3,)
    heading_path: tuple[str, ...] = ("Methods",)
    item_key: str | None = "ITEM1"
    title: str | None = "Paper title"


@dataclass(frozen=True)
class _Chunk:
    doc_id: str = "zot_alpha"
    chunk_id: str = "chunk-1"
    text: str = "safe search text"
    text_start: int = 4
    text_end: int = 20
    role: str = "prose"
    pages: tuple[int, ...] = (3,)
    heading_path: tuple[str, ...] = ("Methods",)


@dataclass(frozen=True)
class _Locator:
    text_start: int = 4
    text_end: int = 20
    pages: tuple[int, ...] = (3,)
    exact: bool = True


class _Index:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.closed = False
        self._last_query_metrics = SimpleNamespace(
            latency_ms=12.3456, input_tokens=7, spend_usd=0.00000091
        )

    def search(self, text: str, **options: object) -> list[_Hit]:
        self.calls.append(("search", text, options))
        return [_Hit()]

    def chunk(self, doc_id: str, chunk_id: str) -> _Chunk:
        self.calls.append(("chunk", doc_id, chunk_id))
        return _Chunk()

    def find_quote(self, doc_id: str, text: str) -> list[_Locator]:
        self.calls.append(("quote", doc_id, text))
        return [_Locator()]

    def _close(self) -> None:
        self.closed = True


def _index_dir(tmp_path: Path) -> Path:
    index = tmp_path / "profile"
    index.mkdir()
    (index / "index.sqlite").touch()
    return index


def test_query_json_forwards_filters_and_prints_metrics(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    index_dir = _index_dir(tmp_path)
    index = _Index()
    monkeypatch.setattr(cli, "open_index", lambda _path: index)

    assert (
        cli.run(
            [
                "query",
                "quoted search",
                "--index",
                str(index_dir),
                "--mode",
                "hybrid",
                "--limit",
                "7",
                "--doc",
                "zot_alpha",
                "--doc",
                "zot_beta",
                "--item-key",
                "ITEM1",
                "--collection",
                "Core",
                "--section",
                "method",
                "--role",
                "body",
                "--all-terms",
                "--explain",
                "--json",
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["latency_ms"] == 12.346
    assert payload["input_tokens"] == 7
    assert payload["spend_usd"] == 0.00000091
    assert payload["rows"] == 1 and payload["result_bytes"] > 0
    assert payload["hits"][0]["lexical_rank"] == 2
    assert payload["hits"][0]["semantic_rank"] == 1
    assert index.calls == [
        (
            "search",
            "quoted search",
            {
                "mode": "hybrid",
                "limit": 7,
                "doc_ids": ["zot_alpha", "zot_beta"],
                "item_keys": ["ITEM1"],
                "collection": "Core",
                "section": "method",
                "roles": ("body",),
                "all_terms": True,
            },
        )
    ]
    assert index.closed


def test_query_plain_hides_explain_ranks_and_prints_zero_spend(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    index_dir = _index_dir(tmp_path)
    index = _Index()
    monkeypatch.setattr(cli, "open_index", lambda _path: index)

    assert cli.run(["query", "text", "--index", str(index_dir)]) == 0

    output = capsys.readouterr().out
    assert "Paper title [zot_alpha:chunk-1]" in output
    assert "lexical_rank" not in output
    assert "latency_ms=12.346 rows=1 result_bytes=" in output
    assert "input_tokens=7 spend_usd=9.1e-07" in output


def test_chunk_and_quote_commands_are_structured_and_provider_free(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    index_dir = _index_dir(tmp_path)
    opened: list[_Index] = []

    def open_fake(_path: Path) -> _Index:
        index = _Index()
        opened.append(index)
        return index

    monkeypatch.setattr(cli, "open_index", open_fake)
    assert cli.run(["chunk", "zot_alpha", "chunk-1", "--index", str(index_dir)]) == 0
    chunk = json.loads(capsys.readouterr().out)
    assert chunk["result"]["text"] == "safe search text"
    assert chunk["spend_usd"] == 0

    assert (
        cli.run(["quote", "zot_alpha", "safe search", "--index", str(index_dir)]) == 0
    )
    quote = json.loads(capsys.readouterr().out)
    assert quote["result"][0]["exact"] is True
    assert quote["spend_usd"] == 0
    assert all(index.closed for index in opened)


def test_metadata_command_resolves_profile_and_prints_measured_report(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    index_dir = _index_dir(tmp_path)
    zotero = tmp_path / "zotero-copy.sqlite"
    zotero.touch()
    observed: list[tuple[Path, str]] = []

    def import_fake(index: Path, copy: str) -> MetadataImportReport:
        observed.append((index, copy))
        return MetadataImportReport(10, 9, 8, 1, 8)

    monkeypatch.setattr(cli, "import_zotero_metadata", import_fake)
    assert (
        cli.run(
            [
                "metadata",
                "--index",
                str(index_dir),
                "--zotero-sqlite",
                str(zotero),
            ]
        )
        == 0
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["matched_items"] == 8
    assert payload["spend_usd"] == 0
    assert payload["latency_ms"] >= 0
    assert observed == [(index_dir.resolve(), str(zotero))]
