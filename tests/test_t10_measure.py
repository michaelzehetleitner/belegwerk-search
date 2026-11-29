from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pytest

from .measure_t10 import (
    FULL_DIMS,
    EmbeddingBatch,
    PaperDataError,
    SampledChunk,
    StoreSample,
    decode_full_vector,
    measure_t10,
    reconstruct_chunk_text,
    sample_store_chunks,
    top_k_overlap,
)


def _ranges(*ranges: tuple[int, int]) -> bytes:
    return struct.pack("<I", len(ranges)) + b"".join(
        struct.pack("<QQ", start, end) for start, end in ranges
    )


def _encoded(vector: np.ndarray) -> str:
    return base64.b64encode(np.asarray(vector, dtype="<f4").tobytes()).decode()


def _make_paper(path: Path, chunk_count: int = 6) -> None:
    units = [f"unit {number}" for number in range(chunk_count)] + ["bibliography"]
    text = "\n\n".join(units)
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for unit in units:
        offsets.append((cursor, cursor + len(unit)))
        cursor += len(unit) + 2

    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE text (utf8 BLOB);
        CREATE TABLE structure (payload BLOB);
        CREATE TABLE "references" (payload BLOB);
        CREATE TABLE receipt (item_key TEXT);
        CREATE TABLE chunks (
            chunk_id TEXT, ordinal INTEGER, text_ranges BLOB, payload BLOB
        );
        CREATE TABLE lean_component_heads (stream_id TEXT, version_id TEXT);
        CREATE TABLE lean_component_versions (
            stream_id TEXT, version_id TEXT, payload BLOB
        );
        """
    )
    connection.execute("INSERT INTO text VALUES (?)", (text.encode(),))
    vectors = []
    for ordinal, (unit, bounds) in enumerate(zip(units, offsets, strict=True)):
        chunk_id = f"chunk-{ordinal}"
        role = "retrievable" if ordinal < chunk_count else "bibliography_reference"
        payload = {
            "retrieval_role": role,
            "text_sha256": hashlib.sha256(unit.encode()).hexdigest(),
        }
        connection.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?)",
            (chunk_id, ordinal, _ranges(bounds), json.dumps(payload).encode()),
        )
        vector = np.zeros(FULL_DIMS, dtype=np.float32)
        vector[ordinal] = 1.0
        vectors.append({"chunk_id": chunk_id, "embedding_base64": _encoded(vector)})
    connection.execute("INSERT INTO lean_component_heads VALUES ('vectors', 'v1')")
    connection.execute(
        "INSERT INTO lean_component_versions VALUES ('vectors', 'v1', ?)",
        (
            json.dumps(
                {
                    "schema": "belegwerk/lean-vector-signal-payload.v2",
                    "vectors": vectors,
                }
            ).encode(),
        ),
    )
    connection.commit()
    connection.close()


def _make_store(tmp_path: Path) -> Path:
    store = tmp_path / "store"
    documents = store / "documents"
    documents.mkdir(parents=True)
    (store / "store-format.json").write_text(
        json.dumps(
            {
                "schema": "belegwerk/lean-paper-store.v1",
                "documents": "documents",
                "store_instance_id": "t10-test",
            }
        )
    )
    for suffix in ("a", "b"):
        doc_dir = documents / f"zot_{suffix}"
        doc_dir.mkdir()
        _make_paper(doc_dir / "paper.sqlite")
    return store


def test_reconstruct_chunk_text_follows_contract_a_rule() -> None:
    text = "first\n\n[§ metadata]\nsecond\n\nthird"
    first_end = text.index("\n\n")
    second_start = first_end + 2
    second_end = text.rindex("\n\n")

    assert (
        reconstruct_chunk_text(
            text, _ranges((0, first_end), (second_start, second_end))
        )
        == "first\n\nsecond"
    )
    with pytest.raises(PaperDataError, match="outside text length"):
        reconstruct_chunk_text(text, _ranges((0, len(text) + 1)))


def test_decode_full_vector_requires_3072_little_endian_floats() -> None:
    expected = np.linspace(-1.0, 1.0, FULL_DIMS, dtype=np.float32)

    assert np.array_equal(decode_full_vector(_encoded(expected)), expected)
    with pytest.raises(PaperDataError, match="expected"):
        decode_full_vector(base64.b64encode(b"short").decode())


def test_store_sampling_is_deterministic_retrievable_and_read_only(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    before = {
        path.relative_to(store): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in store.rglob("*")
        if path.is_file()
    }

    first = sample_store_chunks(store, sample_size=5, seed=17)
    second = sample_store_chunks(store, sample_size=5, seed=17)

    assert first.eligible_chunks == 12
    assert first.papers_seen == 2
    assert not first.paper_failures
    assert [(row.doc_id, row.chunk_id) for row in first.chunks] == [
        (row.doc_id, row.chunk_id) for row in second.chunks
    ]
    assert all(row.text != "bibliography" for row in first.chunks)
    assert all(row.vector.shape == (FULL_DIMS,) for row in first.chunks)
    after = {
        path.relative_to(store): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in store.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_store_sampling_records_sha_mismatch_as_paper_failure(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    paper = store / "documents" / "zot_a" / "paper.sqlite"
    connection = sqlite3.connect(paper)
    payload = {"retrieval_role": "retrievable", "text_sha256": "not-the-hash"}
    connection.execute(
        "UPDATE chunks SET payload = ? WHERE chunk_id = 'chunk-0'",
        (json.dumps(payload).encode(),),
    )
    connection.commit()
    connection.close()

    sample = sample_store_chunks(store, sample_size=5, seed=17)

    assert sample.eligible_chunks == 6
    assert len(sample.paper_failures) == 1
    assert "text_sha256 mismatch" in sample.paper_failures[0]


def test_store_sampling_rejects_manifest_escape_and_skips_symlinks(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    _make_paper(outside / "paper.sqlite")
    (store / "documents" / "zot_symlink").symlink_to(outside, target_is_directory=True)
    assert sample_store_chunks(store, sample_size=5).papers_seen == 2

    manifest = store / "store-format.json"
    payload = json.loads(manifest.read_text())
    payload["documents"] = "../outside"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="documents path"):
        sample_store_chunks(store, sample_size=5)


def test_top_k_overlap_compares_full_and_locally_normalized_head() -> None:
    corpus = np.zeros((3, FULL_DIMS), dtype=np.float32)
    corpus[0, 0] = 1.0
    corpus[1, 1] = 1.0
    corpus[2, 2] = 1.0

    assert top_k_overlap(corpus, corpus[:2], top_k=1) == 1.0


def test_measure_t10_uses_injected_embedder_and_reports_spend() -> None:
    chunks = []
    vectors = np.zeros((12, FULL_DIMS), dtype=np.float32)
    for number in range(12):
        vectors[number, number] = 1.0
        chunks.append(
            SampledChunk("zot_test", f"c{number}", str(number), vectors[number])
        )
    sample = StoreSample(tuple(chunks), 12, 1, ())

    class ExactEmbedder:
        def __call__(self, texts: list[str]) -> EmbeddingBatch:
            return EmbeddingBatch(
                np.stack([vectors[int(text)] for text in texts]), prompt_tokens=42
            )

    report = measure_t10(
        sample,
        ExactEmbedder(),
        query_count=5,
        top_k=3,
        seed=11,
        price_usd_per_million_tokens=0.13,
    )

    assert report.average_top_k_overlap == 1.0
    assert report.passed
    assert report.prompt_tokens == 42
    assert report.spend_usd == pytest.approx(42 * 0.13 / 1_000_000)
