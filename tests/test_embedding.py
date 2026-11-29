from __future__ import annotations

import json
import os
import signal
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import belegwerk_search.index as index_module
from belegwerk_search import open_index
from belegwerk_search.build.embedding import (
    DEFAULT_ROLES,
    EmbeddingEstimate,
    EmbeddingReport,
    _normalise,
    embed_index,
    estimate_embeddings,
)
from belegwerk_search.index import build_index, connect_index, status_data
from belegwerk_search.query import lexical_fold
from belegwerk_search.store import open_store

from .fixture_store import FixtureStore


class FakeProvider:
    def __init__(self) -> None:
        self.batches: list[tuple[str, ...]] = []
        self._lock = threading.Lock()

    def __call__(self, texts):
        with self._lock:
            self.batches.append(tuple(texts))
        vectors = []
        for ordinal, _ in enumerate(texts):
            vector = np.zeros(3_072, dtype=np.float32)
            vector[ordinal % 1_024] = 1
            vectors.append(vector)
        return vectors, 5 * len(texts)


class SignalProvider(FakeProvider):
    def __init__(self) -> None:
        super().__init__()
        self.signalled = False

    def __call__(self, texts):
        result = super().__call__(texts)
        if not self.signalled:
            self.signalled = True
            os.kill(os.getpid(), signal.SIGTERM)
        return result


def _cut_index(fixture_store: FixtureStore, root: Path) -> Path:
    return build_index(open_store(fixture_store.root), root, "v4", no_embed=True)[0]


def test_embedding_estimate_refuses_before_provider_and_mocked_run_is_batched(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _cut_index(fixture_store, tmp_path / "target")
    connection = sqlite3.connect(index_dir / "index.sqlite")
    connection.create_function("lexical_fold", 1, lexical_fold)
    doc_id = fixture_store.documents["plain"]
    seed = connection.execute(
        "SELECT text_len FROM documents WHERE doc_id=?", (doc_id,)
    ).fetchone()[0]
    connection.executemany(
        "INSERT INTO chunks(doc_id,chunk_id,ordinal,text_start,text_end,text,role,"
        "chunking_version,retrieval_role,node_role,scope_label,scope_label_source,"
        "label_source,heading_path_json,pages_json,ranges_json,flags_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            (
                doc_id,
                f"extra-{ordinal}",
                10_000 + ordinal,
                0,
                seed,
                (
                    "literal <|endoftext|> embedding text"
                    if ordinal == 0
                    else f"extra embedding text {ordinal}"
                ),
                "body",
                "fixture",
                "retrievable",
                "body",
                "unknown",
                "unknown",
                "fixture",
                "[]",
                "[]",
                "[[0,1]]",
                "[]",
            )
            for ordinal in range(300)
        ),
    )
    connection.commit()
    connection.close()
    estimate = estimate_embeddings(index_dir)
    provider = FakeProvider()

    with pytest.raises(ValueError, match="exceeds --max-spend-eur"):
        embed_index(index_dir, max_spend_eur=0, provider=provider)
    assert provider.batches == []

    messages: list[str] = []
    report = embed_index(
        index_dir, max_spend_eur=1, provider=provider, emit=messages.append
    )
    assert report.vectors_written == estimate.chunks
    assert report.vectors_reused == 0
    assert report.spend_eur > 0
    assert report.cumulative_spend_eur == pytest.approx(report.spend_eur)
    assert any("<|endoftext|>" in text for batch in provider.batches for text in batch)
    assert provider.batches and max(map(len, provider.batches)) <= 256
    progress = [
        message for message in messages if message.startswith("embedding progress")
    ]
    assert progress and all(
        "rate=" in message
        and "ETA=" in message
        and "spend_eur=" in message
        and "provider_chunks_done=" in message
        and "expected_spend_eur=" in message
        and "spend_ratio=" in message
        for message in progress
    )
    assert "provider_chunks_done=0/" in progress[0]
    assert "expected_spend_eur=0.000000" in progress[0]
    assert "spend_ratio=unknown" in progress[0]
    assert (
        f"provider_chunks_done={estimate.provider_chunks}/{estimate.provider_chunks}"
        in progress[-1]
    )
    assert f"expected_spend_eur={estimate.spend_eur:.6f}" in progress[-1]
    assert f"spend_ratio={report.spend_eur / estimate.spend_eur:.6f}" in progress[-1]
    connection = connect_index(index_dir, read_only=True)
    try:
        assert (
            connection.execute("SELECT count(*) FROM vectors").fetchone()[0]
            == estimate.chunks
        )
        assert (
            connection.execute(
                "SELECT count(*) FROM chunks c LEFT JOIN vectors v ON v.chunk_rowid=c.rowid "
                f"WHERE c.role IN ({','.join('?' for _ in DEFAULT_ROLES)}) "
                "AND v.chunk_rowid IS NULL",
                DEFAULT_ROLES,
            ).fetchone()[0]
            == 0
        )
        assert (
            connection.execute(
                "SELECT state FROM documents WHERE doc_id=?", (doc_id,)
            ).fetchone()[0]
            == "indexed"
        )
    finally:
        connection.close()


def test_embedding_reuses_exact_text_without_constructing_provider(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    source = _cut_index(fixture_store, tmp_path / "source")
    target = _cut_index(fixture_store, tmp_path / "target")
    embed_index(source, max_spend_eur=1, provider=FakeProvider())

    estimate = estimate_embeddings(target, reuse_from=source)
    assert estimate.reused == estimate.chunks and estimate.provider_tokens == 0
    report = embed_index(target, max_spend_eur=0, reuse_from=source)
    assert report.vectors_reused == estimate.chunks
    assert report.provider_tokens == 0 and report.spend_eur == 0


@pytest.mark.parametrize("ceiling", [float("nan"), float("inf"), float("-inf")])
def test_embedding_refuses_nonfinite_ceiling_before_provider(
    fixture_store: FixtureStore, tmp_path: Path, ceiling: float
) -> None:
    index_dir = _cut_index(fixture_store, tmp_path / "target")
    provider = FakeProvider()

    with pytest.raises(ValueError, match="ceiling"):
        embed_index(index_dir, max_spend_eur=ceiling, provider=provider)

    assert provider.batches == []


def test_embedding_requires_full_provider_dimensions_before_truncation() -> None:
    with pytest.raises(ValueError, match="exactly 3072"):
        _normalise(np.ones(1_024, dtype=np.float32))


def test_embedding_sigterm_commits_current_paper_and_resume_does_not_rebuy(
    fixture_store: FixtureStore, tmp_path: Path
) -> None:
    index_dir = _cut_index(fixture_store, tmp_path / "target")
    initial = estimate_embeddings(index_dir)
    first_provider = SignalProvider()

    first = embed_index(
        index_dir, max_spend_eur=1, provider=first_provider, concurrency=1
    )
    assert first.interrupted and first.vectors_written > 0
    remaining = estimate_embeddings(index_dir)
    assert remaining.chunks == initial.chunks - first.vectors_written
    refused_provider = FakeProvider()
    with pytest.raises(ValueError, match="projected total"):
        embed_index(
            index_dir,
            max_spend_eur=first.cumulative_spend_eur,
            provider=refused_provider,
        )
    assert refused_provider.batches == []
    assert status_data(index_dir)["spend_eur"] == pytest.approx(first.spend_eur)
    public = open_index(index_dir)
    try:
        assert public.status().spend_eur == pytest.approx(first.spend_eur)
    finally:
        public._close()

    second_provider = FakeProvider()
    second = embed_index(
        index_dir, max_spend_eur=1, provider=second_provider, concurrency=1
    )
    assert not second.interrupted
    assert (
        sum(map(len, first_provider.batches + second_provider.batches))
        == initial.chunks
    )
    assert (
        second.provider_tokens + first.provider_tokens
        == second.cumulative_provider_tokens
    )
    assert second.cumulative_spend_eur == pytest.approx(
        first.spend_eur + second.spend_eur
    )

    connection = connect_index(index_dir, read_only=True)
    try:
        meta = {
            row[0]: json.loads(row[1])
            for row in connection.execute(
                "SELECT key,value FROM meta WHERE key LIKE 'embedding_%_paid'"
            )
        }
        assert (
            meta["embedding_provider_tokens_paid"] == second.cumulative_provider_tokens
        )
        assert meta["embedding_spend_eur_paid"] == pytest.approx(
            second.cumulative_spend_eur
        )
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert (
            connection.execute(
                "SELECT count(*) FROM (SELECT doc_id,chunk_id FROM chunks "
                "GROUP BY doc_id,chunk_id HAVING count(*)>1)"
            ).fetchone()[0]
            == 0
        )
    finally:
        connection.close()


def test_build_embed_requires_ceiling_and_wires_default_roles_with_mock(
    fixture_store: FixtureStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = open_store(fixture_store.root)
    with pytest.raises(ValueError, match="requires --max-spend-eur"):
        build_index(store, tmp_path / "refused", "v4", embed=True)
    for ordinal, ceiling in enumerate((float("nan"), float("inf"), float("-inf"))):
        with pytest.raises(ValueError, match="ceiling"):
            build_index(
                store,
                tmp_path / f"nonfinite-{ordinal}",
                "v4",
                embed=True,
                max_spend_eur=ceiling,
            )
    observed = {}

    def fake_embed(index_dir, **options):
        observed.update(options)
        time.sleep(0.1)
        return EmbeddingReport(
            EmbeddingEstimate(2, 1, 1, 10, 0.0000013),
            2,
            1,
            10,
            0.0000013,
            False,
            10,
            0.0000013,
        )

    monkeypatch.setattr(index_module, "embed_index", fake_embed)
    started = time.monotonic()
    _, report = build_index(
        store, tmp_path / "built", "v4", embed=True, max_spend_eur=0.01
    )
    elapsed = time.monotonic() - started
    assert observed["roles"] == DEFAULT_ROLES
    assert observed["max_spend_eur"] == 0.01
    assert report.vectors_written == 2 and report.spend_eur == 0.0000013
    assert report.wall_seconds == pytest.approx(elapsed, abs=0.05)
