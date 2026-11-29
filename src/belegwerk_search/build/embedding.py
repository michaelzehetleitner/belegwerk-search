"""Spend-gated, resumable vector population for cut-only indexes."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import signal
import sqlite3
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import sqlite_vec
import tiktoken

from .._env import load_openai_api_key

MODEL = "text-embedding-3-large"
FULL_DIMS = 3_072
STORED_DIMS = 1_024
INPUT_EUR_PER_MILLION = 0.13  # conservative EUR ceiling at USD/EUR parity
MAX_TOKENS = 8_191
MAX_BATCH = 256
DEFAULT_ROLES = ("body", "table", "figure", "formula", "footnote", "caption")


class EmbedProvider(Protocol):
    def __call__(self, texts: Sequence[str]) -> tuple[Sequence[object], int]: ...


class _OpenAIProvider:
    def __init__(self) -> None:
        from openai import OpenAI

        load_openai_api_key()
        self.client = OpenAI()

    def __call__(self, texts: Sequence[str]) -> tuple[Sequence[object], int]:
        response = self.client.embeddings.create(
            model=MODEL,
            input=list(texts),
            dimensions=FULL_DIMS,
            encoding_format="float",
        )
        vectors = [
            row.embedding for row in sorted(response.data, key=lambda row: row.index)
        ]
        return vectors, int(response.usage.total_tokens)


@dataclass(frozen=True)
class EmbeddingEstimate:
    chunks: int
    reused: int
    provider_chunks: int
    provider_tokens: int
    spend_eur: float


@dataclass(frozen=True)
class EmbeddingReport:
    estimate: EmbeddingEstimate
    vectors_written: int
    vectors_reused: int
    # Provider usage and spend for this invocation only.
    provider_tokens: int
    spend_eur: float
    interrupted: bool
    # Paid totals persisted in the index across interrupted/resumed invocations.
    cumulative_provider_tokens: int
    cumulative_spend_eur: float


def _connect(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    database = path / "index.sqlite"
    connection = sqlite3.connect(
        f"file:{database.resolve()}?mode=ro" if read_only else database,
        uri=read_only,
        timeout=60,
    )
    connection.row_factory = sqlite3.Row
    connection.enable_load_extension(True)
    try:
        sqlite_vec.load(connection)
    finally:
        connection.enable_load_extension(False)
    return connection


def _profile(path: Path) -> dict[str, object]:
    return json.loads((path / "profile.json").read_text(encoding="utf-8"))


def _reuse_index(path: Path | None) -> tuple[sqlite3.Connection | None, dict[str, int]]:
    if path is None:
        return None, {}
    profile = _profile(path).get("profile", {})
    if not isinstance(profile, dict) or (
        profile.get("embed_model") != MODEL or profile.get("dims_stored") != STORED_DIMS
    ):
        raise ValueError(
            "--reuse-from must use the same embedding model and dimensions"
        )
    connection = _connect(path, read_only=True)
    hashes = {
        hashlib.sha256(row[0].encode("utf-8")).hexdigest(): int(row[1])
        for row in connection.execute(
            "SELECT c.text,c.rowid FROM chunks c JOIN vectors v ON v.chunk_rowid=c.rowid"
        )
    }
    return connection, hashes


def _pending(
    connection: sqlite3.Connection,
    roles: tuple[str, ...],
    *,
    doc_id: str | None = None,
) -> Iterable[sqlite3.Row]:
    document_filter = " AND c.doc_id=?" if doc_id is not None else ""
    parameters = (*roles, *((doc_id,) if doc_id is not None else ()))
    return connection.execute(
        "SELECT c.rowid,c.doc_id,c.text,c.flags_json FROM chunks c "
        "LEFT JOIN vectors v ON v.chunk_rowid=c.rowid "
        f"WHERE v.chunk_rowid IS NULL AND c.role IN ({','.join('?' for _ in roles)}) "
        f"{document_filter} "
        "ORDER BY c.doc_id,c.ordinal",
        parameters,
    )


def _pending_document_ids(
    connection: sqlite3.Connection, roles: tuple[str, ...]
) -> list[str]:
    return [
        str(row[0])
        for row in connection.execute(
            "SELECT DISTINCT c.doc_id FROM chunks c "
            "LEFT JOIN vectors v ON v.chunk_rowid=c.rowid "
            f"WHERE v.chunk_rowid IS NULL AND c.role IN ({','.join('?' for _ in roles)}) "
            "ORDER BY c.doc_id",
            roles,
        )
    ]


def _paid_totals(connection: sqlite3.Connection) -> tuple[int, float]:
    values = {
        str(row[0]): json.loads(row[1])
        for row in connection.execute(
            "SELECT key,value FROM meta WHERE key IN "
            "('embedding_provider_tokens_paid','embedding_spend_eur_paid')"
        )
    }
    tokens = int(values.get("embedding_provider_tokens_paid", 0))
    spend = float(
        values.get(
            "embedding_spend_eur_paid", tokens * INPUT_EUR_PER_MILLION / 1_000_000
        )
    )
    return tokens, spend


def _token_ids(text: str, encoding: object) -> list[int]:
    return encoding.encode(text, disallowed_special=())


def _encoded(text: str, encoding: object) -> tuple[str, int, bool]:
    tokens = _token_ids(text, encoding)
    truncated = len(tokens) > MAX_TOKENS
    selected = tokens[:MAX_TOKENS]
    return encoding.decode(selected) if truncated else text, len(selected), truncated


def estimate_embeddings(
    index_dir: str | Path,
    *,
    reuse_from: str | Path | None = None,
    roles: tuple[str, ...] = DEFAULT_ROLES,
    emit: Callable[[str], None] | None = None,
) -> EmbeddingEstimate:
    connection = _connect(Path(index_dir), read_only=True)
    reuse, hashes = _reuse_index(Path(reuse_from) if reuse_from else None)
    try:
        encoding = tiktoken.encoding_for_model(MODEL)
        chunks = reused = tokens = 0
        last_progress = time.monotonic()
        for row in _pending(connection, roles):
            chunks += 1
            digest = hashlib.sha256(row[2].encode("utf-8")).hexdigest()
            if digest in hashes:
                reused += 1
            else:
                tokens += len(_token_ids(row[2], encoding)[:MAX_TOKENS])
            now = time.monotonic()
            if emit is not None and now - last_progress >= 25:
                emit(
                    f"embedding estimate progress chunks={chunks} reused={reused} "
                    f"tokens={tokens}"
                )
                last_progress = now
        return EmbeddingEstimate(
            chunks,
            reused,
            chunks - reused,
            tokens,
            tokens * INPUT_EUR_PER_MILLION / 1_000_000,
        )
    finally:
        connection.close()
        if reuse is not None:
            reuse.close()


def _normalise(vector: object) -> bytes:
    full = np.asarray(vector, dtype=np.float32)
    if full.shape != (FULL_DIMS,):
        raise ValueError(f"embedding must contain exactly {FULL_DIMS} values")
    head = full[:STORED_DIMS].copy()
    norm = float(np.linalg.norm(head))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("embedding head has no finite nonzero norm")
    head /= norm
    return head.astype("<f4", copy=False).tobytes()


def embed_index(
    index_dir: str | Path,
    *,
    max_spend_eur: float,
    reuse_from: str | Path | None = None,
    roles: tuple[str, ...] = DEFAULT_ROLES,
    provider: EmbedProvider | None = None,
    concurrency: int = 8,
    emit: Callable[[str], None] = print,
) -> EmbeddingReport:
    if (
        not math.isfinite(max_spend_eur)
        or max_spend_eur < 0
        or not 1 <= concurrency <= 8
        or not roles
    ):
        raise ValueError("embedding ceiling, concurrency, and roles must be valid")
    directory = Path(index_dir)
    estimate = estimate_embeddings(
        directory, reuse_from=reuse_from, roles=roles, emit=emit
    )
    connection = _connect(directory)
    reuse: sqlite3.Connection | None = None
    try:
        cumulative_tokens, cumulative_spend = _paid_totals(connection)
        projected_spend = cumulative_spend + estimate.spend_eur
        emit(
            f"embedding estimate chunks={estimate.chunks} reused={estimate.reused} "
            f"tokens={estimate.provider_tokens} spend_eur={estimate.spend_eur:.6f} "
            f"already_paid_eur={cumulative_spend:.6f} "
            f"projected_total_eur={projected_spend:.6f}"
        )
        if estimate.spend_eur > max_spend_eur:
            raise ValueError(
                f"embedding spend for this run EUR {estimate.spend_eur:.6f} exceeds "
                f"--max-spend-eur {max_spend_eur:.6f} (already paid "
                f"{cumulative_spend:.6f}, projected total {projected_spend:.6f})"
            )
        reuse, hashes = _reuse_index(Path(reuse_from) if reuse_from else None)
        encoding = tiktoken.encoding_for_model(MODEL)
        if provider is None and estimate.provider_chunks:
            provider = _OpenAIProvider()
        document_ids = _pending_document_ids(connection, roles)
        document_count = len(document_ids)
        stop = False
        old_handler = signal.getsignal(signal.SIGTERM)

        def request_stop(_signum: int, _frame: object) -> None:
            nonlocal stop
            stop = True

        signal.signal(signal.SIGTERM, request_stop)
        written = reused_count = actual_tokens = 0
        provider_chunks_done = expected_tokens_done = 0
        started = time.monotonic()

        def progress(done: int) -> None:
            elapsed = max(time.monotonic() - started, 1e-9)
            rate = done / elapsed
            eta = (document_count - done) / rate if rate else float("inf")
            eta_text = f"{eta:.1f}s" if math.isfinite(eta) else "unknown"
            expected_spend = expected_tokens_done * INPUT_EUR_PER_MILLION / 1_000_000
            actual_spend = actual_tokens * INPUT_EUR_PER_MILLION / 1_000_000
            spend_ratio = (
                f"{actual_spend / expected_spend:.6f}" if expected_spend else "unknown"
            )
            emit(
                f"embedding progress done={done}/{document_count} rate={rate:.2f} "
                f"papers/s ETA={eta_text} spend_eur={actual_spend:.6f} "
                f"provider_chunks_done={provider_chunks_done}/"
                f"{estimate.provider_chunks} expected_spend_eur={expected_spend:.6f} "
                f"spend_ratio={spend_ratio}"
            )

        progress(0)
        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=concurrency
            ) as executor:
                for done, doc_id in enumerate(document_ids, 1):
                    if stop:
                        break
                    paper = list(_pending(connection, roles, doc_id=doc_id))
                    values: dict[int, bytes] = {}
                    requests: list[tuple[list[sqlite3.Row], list[str], int]] = []
                    for offset in range(0, len(paper), MAX_BATCH):
                        batch_rows = paper[offset : offset + MAX_BATCH]
                        texts: list[str] = []
                        provider_rows: list[sqlite3.Row] = []
                        expected_tokens = 0
                        for row in batch_rows:
                            digest = hashlib.sha256(
                                row["text"].encode("utf-8")
                            ).hexdigest()
                            reuse_rowid = hashes.get(digest)
                            if reuse is not None and reuse_rowid is not None:
                                vector = reuse.execute(
                                    "SELECT embedding FROM vectors WHERE chunk_rowid=?",
                                    (reuse_rowid,),
                                ).fetchone()[0]
                                values[int(row["rowid"])] = bytes(vector)
                                reused_count += 1
                            else:
                                text, token_count, _ = _encoded(row["text"], encoding)
                                texts.append(text)
                                provider_rows.append(row)
                                expected_tokens += token_count
                        if texts:
                            requests.append((provider_rows, texts, expected_tokens))
                    assert provider is not None or not requests
                    futures = {
                        executor.submit(provider, texts): (batch_rows, expected_tokens)
                        for batch_rows, texts, expected_tokens in requests
                    }
                    pending = set(futures)
                    paper_tokens = 0
                    while pending:
                        completed, pending = concurrent.futures.wait(
                            pending,
                            timeout=25.0,
                            return_when=concurrent.futures.FIRST_COMPLETED,
                        )
                        if not completed:
                            progress(done - 1)
                            continue
                        for future in completed:
                            batch_rows, expected_tokens = futures[future]
                            vectors, tokens = future.result()
                            if len(vectors) != len(batch_rows):
                                raise ValueError(
                                    "embedding provider returned the wrong vector count"
                                )
                            paper_tokens += int(tokens)
                            actual_tokens += int(tokens)
                            provider_chunks_done += len(batch_rows)
                            expected_tokens_done += expected_tokens
                            values.update(
                                (int(row["rowid"]), _normalise(vector))
                                for row, vector in zip(batch_rows, vectors, strict=True)
                            )
                        if pending:
                            progress(done - 1)
                    next_cumulative_tokens = cumulative_tokens + paper_tokens
                    next_cumulative_spend = (
                        cumulative_spend
                        + paper_tokens * INPUT_EUR_PER_MILLION / 1_000_000
                    )
                    connection.execute("BEGIN IMMEDIATE")
                    try:
                        connection.executemany(
                            "INSERT INTO vectors(chunk_rowid,embedding) VALUES(?,?)",
                            values.items(),
                        )
                        for row in paper:
                            flags = json.loads(row["flags_json"])
                            _, _, truncated = _encoded(row["text"], encoding)
                            if truncated and "truncated=1" not in flags:
                                flags.append("truncated=1")
                            connection.execute(
                                "UPDATE chunks SET vector_model=?,flags_json=? WHERE rowid=?",
                                (MODEL, json.dumps(flags), row["rowid"]),
                            )
                        connection.execute(
                            "UPDATE documents SET state='indexed' WHERE doc_id=?",
                            (doc_id,),
                        )
                        connection.executemany(
                            "INSERT INTO meta(key,value) VALUES(?,?) "
                            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                            (
                                (
                                    "embedding_provider_tokens_paid",
                                    json.dumps(next_cumulative_tokens),
                                ),
                                (
                                    "embedding_spend_eur_paid",
                                    json.dumps(next_cumulative_spend),
                                ),
                            ),
                        )
                        connection.commit()
                    except BaseException:
                        connection.rollback()
                        raise
                    cumulative_tokens = next_cumulative_tokens
                    cumulative_spend = next_cumulative_spend
                    written += len(values)
                    progress(done)
                    if stop:
                        break
        finally:
            signal.signal(signal.SIGTERM, old_handler)
        return EmbeddingReport(
            estimate,
            written,
            reused_count,
            actual_tokens,
            actual_tokens * INPUT_EUR_PER_MILLION / 1_000_000,
            stop,
            cumulative_tokens,
            cumulative_spend,
        )
    finally:
        connection.close()
        if reuse is not None:
            reuse.close()
