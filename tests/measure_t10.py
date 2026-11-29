"""Measure Contract-B T10 truncation quality against a Contract-A store."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import re
import sqlite3
import struct
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from belegwerk_search._env import load_openai_api_key

STORE_SCHEMA = "belegwerk/lean-paper-store.v1"
VECTOR_SCHEMA = "belegwerk/lean-vector-signal-payload.v2"
MODEL = "text-embedding-3-large"
FULL_DIMS = 3_072
TRUNCATED_DIMS = 1_024
DEFAULT_SEED = 20260821
DEFAULT_SAMPLE_SIZE = 2_000
DEFAULT_QUERY_COUNT = 200
DEFAULT_TOP_K = 10
T10_GATE = 0.9
# Historical budget input; verify and override before any provider-backed run.
DEFAULT_INPUT_USD_PER_MILLION_TOKENS = 0.13
SECTION_MARKER = re.compile(r"(?m)^\[§\s+([^\]\n]+)\][^\S\n]*(?:\n|$)")
PUBLIC_TABLES = frozenset({"text", "structure", "references", "receipt"})

FloatArray = npt.NDArray[np.float32]


class PaperDataError(ValueError):
    """A structural Contract-A error in one paper."""


@dataclass(frozen=True)
class SampledChunk:
    doc_id: str
    chunk_id: str
    text: str
    vector: FloatArray


@dataclass(frozen=True)
class StoreSample:
    chunks: tuple[SampledChunk, ...]
    eligible_chunks: int
    papers_seen: int
    paper_failures: tuple[str, ...]


@dataclass(frozen=True)
class EmbeddingBatch:
    vectors: FloatArray
    prompt_tokens: int


class Embedder(Protocol):
    def __call__(self, texts: Sequence[str]) -> EmbeddingBatch: ...


@dataclass(frozen=True)
class T10Report:
    sample_size: int
    query_count: int
    top_k: int
    average_top_k_overlap: float
    gate: float
    passed: bool
    prompt_tokens: int
    spend_usd: float
    price_usd_per_million_tokens: float
    sampling_seconds: float
    ranking_seconds: float
    eligible_chunks: int
    papers_seen: int
    papers_failed: int
    seed: int


@dataclass(frozen=True)
class _Candidate:
    doc_id: str
    chunk_id: str
    text: str
    embedding_base64: str


def _connect_read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    return connection


def _decode_json(value: object, *, label: str) -> object:
    try:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if not isinstance(value, str):
            raise TypeError(f"expected text or bytes, got {type(value).__name__}")
        return json.loads(value)
    except (TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PaperDataError(f"undecodable JSON in {label}: {exc}") from exc


def decode_text_ranges(value: bytes) -> tuple[tuple[int, int], ...]:
    """Decode the Contract-A little-endian legacy chunk range format."""
    if len(value) < 4:
        raise PaperDataError("text_ranges is shorter than its count header")
    count = struct.unpack_from("<I", value)[0]
    expected = 4 + count * 16
    if len(value) != expected:
        raise PaperDataError(
            f"text_ranges has {len(value)} bytes; expected {expected} for {count} ranges"
        )
    return tuple(struct.iter_unpack("<QQ", value[4:]))


def reconstruct_chunk_text(text: str, text_ranges: bytes) -> str:
    """Reconstruct legacy chunk text exactly as Contract A section A.6 specifies."""
    parts: list[str] = []
    for start, end in decode_text_ranges(text_ranges):
        if start > end or end > len(text):
            raise PaperDataError(
                f"chunk range [{start}, {end}) is outside text length {len(text)}"
            )
        part = SECTION_MARKER.sub("", text[start:end]).strip()
        if part:
            parts.append(part)
    return "\n\n".join(parts)


def decode_full_vector(value: str) -> FloatArray:
    """Decode one base64 little-endian float32 vector and validate its shape."""
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, TypeError) as exc:
        raise PaperDataError(f"invalid embedding_base64: {exc}") from exc
    expected = FULL_DIMS * np.dtype("<f4").itemsize
    if len(raw) != expected:
        raise PaperDataError(f"vector has {len(raw)} bytes; expected {expected}")
    vector = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    if not np.all(np.isfinite(vector)) or float(np.linalg.norm(vector)) == 0.0:
        raise PaperDataError("vector contains non-finite values or has zero norm")
    return vector


def _paper_candidates(doc_dir: Path) -> list[_Candidate]:
    paper_path = doc_dir / "paper.sqlite"
    if paper_path.is_symlink() or not paper_path.is_file():
        raise PaperDataError("paper.sqlite is missing")

    try:
        connection = _connect_read_only(paper_path)
    except sqlite3.Error as exc:
        raise PaperDataError(f"cannot open paper.sqlite read-only: {exc}") from exc
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        missing = sorted(PUBLIC_TABLES - tables)
        if missing:
            raise PaperDataError(f"missing public table(s): {', '.join(missing)}")

        text_row = connection.execute("SELECT utf8 FROM text").fetchone()
        if text_row is None:
            raise PaperDataError("text table has no row")
        try:
            text = bytes(text_row[0]).decode("utf-8")
        except (TypeError, UnicodeDecodeError) as exc:
            raise PaperDataError(f"text.utf8 is not decodable UTF-8: {exc}") from exc

        try:
            head = connection.execute(
                "SELECT version_id FROM lean_component_heads "
                "WHERE stream_id = 'vectors'"
            ).fetchone()
        except sqlite3.Error as exc:
            raise PaperDataError(f"cannot read vectors head: {exc}") from exc
        if head is None:
            return []
        version = connection.execute(
            "SELECT payload FROM lean_component_versions "
            "WHERE stream_id = 'vectors' AND version_id = ?",
            (head[0],),
        ).fetchone()
        if version is None:
            raise PaperDataError(f"vectors version {head[0]!r} is missing")
        vector_payload = _decode_json(version[0], label="vectors payload")
        if not isinstance(vector_payload, dict):
            raise PaperDataError("vectors payload is not an object")
        if vector_payload.get("schema") != VECTOR_SCHEMA:
            raise PaperDataError(
                f"unknown vectors payload schema {vector_payload.get('schema')!r}"
            )
        vector_rows = vector_payload.get("vectors")
        if not isinstance(vector_rows, list):
            raise PaperDataError("vectors payload has no vectors list")
        encoded_by_chunk: dict[str, str] = {}
        for row in vector_rows:
            if not isinstance(row, dict):
                raise PaperDataError("vectors payload contains a non-object row")
            chunk_id = row.get("chunk_id")
            encoded = row.get("embedding_base64")
            if not isinstance(chunk_id, str) or not isinstance(encoded, str):
                raise PaperDataError(
                    "vector row lacks string chunk_id or embedding_base64"
                )
            if chunk_id in encoded_by_chunk:
                raise PaperDataError(f"duplicate vector for chunk {chunk_id}")
            encoded_by_chunk[chunk_id] = encoded

        candidates: list[_Candidate] = []
        for chunk_id, text_ranges, raw_payload in connection.execute(
            "SELECT chunk_id, text_ranges, payload FROM chunks ORDER BY ordinal"
        ):
            payload = _decode_json(raw_payload, label=f"chunk {chunk_id} payload")
            if not isinstance(payload, dict):
                raise PaperDataError(f"chunk {chunk_id} payload is not an object")
            chunk_text = reconstruct_chunk_text(text, bytes(text_ranges))
            actual_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            if payload.get("text_sha256") != actual_hash:
                raise PaperDataError(f"chunk {chunk_id} text_sha256 mismatch")
            encoded = encoded_by_chunk.get(str(chunk_id))
            if payload.get("retrieval_role") == "retrievable" and encoded is not None:
                candidates.append(
                    _Candidate(doc_dir.name, str(chunk_id), chunk_text, encoded)
                )
        return candidates
    except sqlite3.Error as exc:
        raise PaperDataError(f"SQLite structure error: {exc}") from exc
    finally:
        connection.close()


def sample_store_chunks(
    store_root: Path,
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    progress: Callable[[int, int, int], None] | None = None,
) -> StoreSample:
    """Uniformly reservoir-sample retrievable chunks that have legacy vectors."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    store_root = store_root.expanduser().resolve()
    try:
        store_format = json.loads((store_root / "store-format.json").read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot decode store-format.json: {exc}") from exc
    if store_format.get("schema") != STORE_SCHEMA:
        raise ValueError(f"unknown store schema {store_format.get('schema')!r}")

    documents_name = store_format.get("documents")
    if not isinstance(documents_name, str):
        raise TypeError("store-format.json documents must be a string")
    if documents_name != "documents":
        raise ValueError("Contract A requires the documents path to be 'documents'")
    documents_dir = store_root / documents_name
    doc_dirs = sorted(
        path
        for path in documents_dir.iterdir()
        if path.name.startswith("zot_") and not path.is_symlink() and path.is_dir()
    )
    rng = random.Random(seed)
    reservoir: list[_Candidate] = []
    eligible = 0
    failures: list[str] = []

    for paper_number, doc_dir in enumerate(doc_dirs, start=1):
        try:
            candidates = _paper_candidates(doc_dir)
        except PaperDataError as exc:
            failures.append(f"{doc_dir.name}: {exc}")
            candidates = []
        for candidate in candidates:
            eligible += 1
            if len(reservoir) < sample_size:
                reservoir.append(candidate)
            else:
                slot = rng.randrange(eligible)
                if slot < sample_size:
                    reservoir[slot] = candidate
        if progress is not None:
            progress(paper_number, len(doc_dirs), eligible)

    if eligible < sample_size:
        raise ValueError(
            f"store has only {eligible} eligible chunks; sample_size is {sample_size}"
        )
    chunks = tuple(
        SampledChunk(
            candidate.doc_id,
            candidate.chunk_id,
            candidate.text,
            decode_full_vector(candidate.embedding_base64),
        )
        for candidate in reservoir
    )
    return StoreSample(chunks, eligible, len(doc_dirs), tuple(failures))


def l2_normalize(matrix: npt.ArrayLike) -> FloatArray:
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("vectors must be a two-dimensional matrix")
    if not np.all(np.isfinite(values)):
        raise ValueError("vectors contain non-finite values")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("vectors contain a zero-norm row")
    return np.asarray(values / norms, dtype=np.float32)


def top_k_overlap(
    corpus_vectors: npt.ArrayLike,
    query_vectors: npt.ArrayLike,
    *,
    truncated_dims: int = TRUNCATED_DIMS,
    top_k: int = DEFAULT_TOP_K,
) -> float:
    """Average top-k set overlap between full and locally truncated rankings."""
    full_corpus = l2_normalize(corpus_vectors)
    full_queries = l2_normalize(query_vectors)
    if full_corpus.shape[1] != full_queries.shape[1]:
        raise ValueError("corpus and query vector dimensions differ")
    if not 0 < truncated_dims <= full_corpus.shape[1]:
        raise ValueError("truncated_dims is outside the vector width")
    if not 0 < top_k <= full_corpus.shape[0]:
        raise ValueError("top_k is outside the corpus size")

    short_corpus = l2_normalize(full_corpus[:, :truncated_dims])
    short_queries = l2_normalize(full_queries[:, :truncated_dims])
    full_scores = full_queries @ full_corpus.T
    short_scores = short_queries @ short_corpus.T
    full_top = np.argsort(-full_scores, axis=1, kind="stable")[:, :top_k]
    short_top = np.argsort(-short_scores, axis=1, kind="stable")[:, :top_k]
    overlaps = [
        len(set(full_row).intersection(short_row)) / top_k
        for full_row, short_row in zip(full_top, short_top, strict=True)
    ]
    return float(np.mean(overlaps))


def measure_t10(
    sample: StoreSample,
    embedder: Embedder,
    *,
    query_count: int = DEFAULT_QUERY_COUNT,
    top_k: int = DEFAULT_TOP_K,
    seed: int = DEFAULT_SEED,
    price_usd_per_million_tokens: float = DEFAULT_INPUT_USD_PER_MILLION_TOKENS,
    sampling_seconds: float = 0.0,
) -> T10Report:
    """Embed sampled texts and calculate the Contract-B T10 result."""
    if not 0 < query_count <= len(sample.chunks):
        raise ValueError("query_count must be between one and sample size")
    if price_usd_per_million_tokens < 0:
        raise ValueError("input token price must not be negative")

    query_indices = random.Random(seed).sample(range(len(sample.chunks)), query_count)
    query_texts = [sample.chunks[index].text for index in query_indices]
    started = time.perf_counter()
    embedded = embedder(query_texts)
    query_vectors = np.asarray(embedded.vectors, dtype=np.float32)
    if query_vectors.shape != (query_count, FULL_DIMS):
        raise ValueError(
            f"embedder returned shape {query_vectors.shape}; "
            f"expected {(query_count, FULL_DIMS)}"
        )
    corpus_vectors = np.stack([chunk.vector for chunk in sample.chunks])
    overlap = top_k_overlap(corpus_vectors, query_vectors, top_k=top_k)
    ranking_seconds = time.perf_counter() - started
    spend = embedded.prompt_tokens * price_usd_per_million_tokens / 1_000_000
    return T10Report(
        sample_size=len(sample.chunks),
        query_count=query_count,
        top_k=top_k,
        average_top_k_overlap=overlap,
        gate=T10_GATE,
        passed=overlap >= T10_GATE,
        prompt_tokens=embedded.prompt_tokens,
        spend_usd=spend,
        price_usd_per_million_tokens=price_usd_per_million_tokens,
        sampling_seconds=sampling_seconds,
        ranking_seconds=ranking_seconds,
        eligible_chunks=sample.eligible_chunks,
        papers_seen=sample.papers_seen,
        papers_failed=len(sample.paper_failures),
        seed=seed,
    )


class OpenAIEmbedder:
    """Live full-width embedding adapter; construct only after spend is printed."""

    def __init__(self, *, batch_size: int = 64) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        from openai import OpenAI

        self._client = OpenAI()
        self._batch_size = batch_size

    def __call__(self, texts: Sequence[str]) -> EmbeddingBatch:
        vectors: list[list[float]] = []
        prompt_tokens = 0
        for start in range(0, len(texts), self._batch_size):
            response = self._client.embeddings.create(
                model=MODEL,
                input=list(texts[start : start + self._batch_size]),
                dimensions=FULL_DIMS,
                encoding_format="float",
            )
            vectors.extend(
                row.embedding for row in sorted(response.data, key=lambda x: x.index)
            )
            prompt_tokens += int(response.usage.prompt_tokens)
        return EmbeddingBatch(np.asarray(vectors, dtype=np.float32), prompt_tokens)


def estimate_prompt_tokens(texts: Sequence[str]) -> int:
    import tiktoken

    encoding = tiktoken.encoding_for_model(MODEL)
    return sum(len(encoding.encode(text, disallowed_special=())) for text in texts)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--query-count", type=int, default=DEFAULT_QUERY_COUNT)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--price-usd-per-million-tokens",
        type=float,
        default=DEFAULT_INPUT_USD_PER_MILLION_TOKENS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    load_openai_api_key()
    last_progress = 0.0
    progress_started = time.monotonic()

    def progress(done: int, total: int, eligible: int) -> None:
        nonlocal last_progress
        now = time.monotonic()
        if done == total or now - last_progress >= 30.0:
            rate = done / max(now - progress_started, 1e-9)
            eta = (total - done) / rate if rate else float("inf")
            eta_text = f"{eta:.1f}s" if eta != float("inf") else "unknown"
            print(
                f"t10 sample: done={done}/{total} eligible_chunks={eligible} "
                f"rate={rate:.2f} papers/s ETA={eta_text}",
                file=sys.stderr,
                flush=True,
            )
            last_progress = now

    sampling_started = time.perf_counter()
    sample = sample_store_chunks(
        args.store, sample_size=args.sample_size, seed=args.seed, progress=progress
    )
    sampling_seconds = time.perf_counter() - sampling_started
    if sample.paper_failures:
        for failure in sample.paper_failures:
            print(f"t10 paper failure: {failure}", file=sys.stderr)

    query_indices = random.Random(args.seed).sample(
        range(len(sample.chunks)), args.query_count
    )
    query_texts = [sample.chunks[index].text for index in query_indices]
    estimated_tokens = estimate_prompt_tokens(query_texts)
    spend_ceiling = estimated_tokens * args.price_usd_per_million_tokens / 1_000_000
    print(
        f"t10 embedding: queries={args.query_count} estimated_tokens={estimated_tokens} "
        f"spend_ceiling_usd={spend_ceiling:.8f}",
        file=sys.stderr,
        flush=True,
    )

    report = measure_t10(
        sample,
        OpenAIEmbedder(batch_size=args.batch_size),
        query_count=args.query_count,
        top_k=args.top_k,
        seed=args.seed,
        price_usd_per_million_tokens=args.price_usd_per_million_tokens,
        sampling_seconds=sampling_seconds,
    )
    print(json.dumps(asdict(report), sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
