from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pytest

from .measure_t4_t5 import (
    estimate_provider_tokens,
    measure_cold_open,
    measure_t4_t5,
    sample_chunk_texts,
    spend_ceiling,
)


def _make_index(path: Path, rows: int = 20) -> Path:
    path.mkdir()
    database = path / "index.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE chunks (text TEXT)")
    connection.executemany(
        "INSERT INTO chunks(text) VALUES (?)",
        [(f"deterministic chunk {number}",) for number in range(rows)],
    )
    connection.commit()
    connection.close()
    return path


def test_chunk_sample_is_deterministic_nonempty_and_read_only(tmp_path: Path) -> None:
    index = _make_index(tmp_path / "index")
    database = index / "index.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("INSERT INTO chunks(text) VALUES ('   ')")
    connection.commit()
    connection.close()
    before = database.stat()

    first = sample_chunk_texts(index, sample_size=8, seed=73)
    second = sample_chunk_texts(index, sample_size=8, seed=73)

    assert first == second
    assert len(first) == len(set(first)) == 8
    assert all(text.strip() for text in first)
    after = database.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def test_chunk_sample_refuses_an_undersized_index(tmp_path: Path) -> None:
    index = _make_index(tmp_path / "index", rows=2)

    with pytest.raises(ValueError, match="need 3"):
        sample_chunk_texts(index, sample_size=3)


@dataclass
class _Metrics:
    latency_ms: float
    input_tokens: int
    spend_usd: float
    mode: str


class _FakeIndex:
    def __init__(self) -> None:
        self.last_query_metrics = _Metrics(0.0, 0, 0.0, "lexical")
        self.calls: list[tuple[str, str, int]] = []

    def search(self, query: str, *, mode: str, limit: int) -> list[object]:
        self.calls.append((query, mode, limit))
        provider = mode in {"semantic", "hybrid"}
        self.last_query_metrics = _Metrics(
            7.0,
            len(query) if provider else 0,
            len(query) * 0.000001 if provider else 0.0,
            mode,
        )
        return []


class _Clock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        self.value += 0.001
        return self.value


def test_measurement_uses_injected_index_and_reports_each_gate() -> None:
    fake = _FakeIndex()
    queries = ("one", "two words", "three")

    report = measure_t4_t5(
        lambda _path: fake,
        Path("unused"),
        queries,
        seed=17,
        limit=4,
        estimated_tokens=91,
        clock=_Clock(),
    )

    assert report.passed
    assert report.cold_open.seconds == pytest.approx(0.001)
    assert report.lexical.p50_ms == pytest.approx(1.0)
    assert report.semantic.p50_ms == pytest.approx(1.0)
    assert report.hybrid.p50_ms == pytest.approx(1.0)
    assert len(report.lexical.latencies_ms) == 3
    assert len(fake.calls) == 12  # one warmup plus three measurements per mode
    assert report.input_tokens == 2 * (len("one") + sum(map(len, queries)))
    assert report.spend_usd == pytest.approx(report.input_tokens * 0.000001)
    assert report.estimated_provider_input_tokens == 91


def test_cold_open_can_be_measured_before_database_sampling() -> None:
    fake = _FakeIndex()

    opened, report = measure_cold_open(
        lambda _path: fake, Path("unused"), clock=_Clock()
    )

    assert opened is fake
    assert report.seconds == pytest.approx(0.001)
    assert report.passed


def test_provider_modes_require_usage_metrics() -> None:
    class NoMetrics:
        def search(self, query: str, *, mode: str, limit: int) -> list[object]:
            return []

    with pytest.raises(RuntimeError, match="last_query_metrics"):
        measure_t4_t5(
            lambda _path: NoMetrics(),
            Path("unused"),
            ("query",),
            clock=_Clock(),
        )


def test_token_estimate_and_spend_ceiling_are_positive() -> None:
    tokens = estimate_provider_tokens(("a short query", "literal <|endoftext|> text"))

    assert tokens > 0
    assert spend_ceiling(tokens) == pytest.approx(tokens * 1.1 * 0.13 / 1_000_000)


def test_gate_report_is_json_serializable() -> None:
    fake = _FakeIndex()
    report = measure_t4_t5(
        lambda _path: fake,
        Path("unused"),
        ("query",),
        estimated_tokens=4,
        clock=_Clock(),
    )

    payload = json.loads(json.dumps(report, default=lambda value: value.__dict__))
    assert payload["sample_size"] == 1
    assert payload["semantic"]["input_tokens"] > 0
