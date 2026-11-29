"""Local embedding client and resumable population, committing one paper at a time."""

from __future__ import annotations

import json
import math
import signal
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..ollama import DEFAULT_URL, DIMENSIONS, MODEL, QUERY_INSTRUCTION, validate_url
from ..user_profile import read_user_profile
from .embedding import EmbeddingEstimate, EmbeddingReport, _connect, _pending


def validate_vectors(vectors: object, count: int) -> list[list[float]]:
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ValueError("Ollama returned the wrong number of embeddings")
    result = []
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != DIMENSIONS:
            raise ValueError("Ollama embedding must contain exactly 1024 values")
        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in vector
        ):
            raise ValueError(
                "Ollama embedding contains non-finite or non-numeric values"
            )
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            raise ValueError("Ollama embedding has zero norm")
        result.append([float(value / norm) for value in vector])
    return result


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


class OllamaProvider:
    """No API key, no external endpoint, no truncation and no OpenAI fallback."""

    def __init__(self, url: str = DEFAULT_URL, *, timeout: float = 30):
        self.url = validate_url(url)
        self.timeout = timeout
        self.last_seconds = 0.0
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirects()
        )

    def __call__(self, texts: Sequence[str]) -> tuple[list[list[float]], int]:
        if not texts or any(
            not isinstance(text, str) or not text.strip() for text in texts
        ):
            raise ValueError("Ollama embedding input must be nonempty text")
        body = {
            "model": MODEL,
            "input": list(texts),
            "truncate": False,
            "keep_alive": "5m",
            "options": {"num_ctx": 4096, "num_batch": 512},
        }
        request = urllib.request.Request(
            self.url + "/api/embed",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise ValueError(
                    f"Ollama model {MODEL} is unavailable; install the selected model"
                ) from error
            raise ValueError(
                f"Ollama refused embedding input (HTTP {error.code}); no text was silently truncated"
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise ValueError(
                "Ollama is unavailable or timed out; lexical search remains available"
            ) from error
        self.last_seconds = time.perf_counter() - started
        if not isinstance(payload, dict) or "embeddings" not in payload:
            raise ValueError("Ollama returned an invalid embedding response")
        if payload.get("model", MODEL) != MODEL:
            raise ValueError("Ollama returned embeddings for a different model")
        vectors = validate_vectors(payload.get("embeddings"), len(texts))
        tokens = payload.get("prompt_eval_count", 0)
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
            raise ValueError("Ollama returned invalid input-token usage")
        return vectors, tokens

    def embed_query(self, text: str) -> tuple[list[float], int, float]:
        vectors, tokens = self([f"Instruct: {QUERY_INSTRUCTION}\nQuery: {text}"])
        return vectors[0], tokens, 0.0


def embed_index_ollama(
    directory: Path,
    *,
    roles: tuple[str, ...],
    emit,
    max_spend_eur: float | None = None,
    reuse_from=None,
    provider=None,
) -> EmbeddingReport:
    if not roles or (
        max_spend_eur is not None
        and (not math.isfinite(max_spend_eur) or max_spend_eur < 0)
    ):
        raise ValueError("embedding roles and optional ceiling must be valid")
    if reuse_from is not None:
        raise ValueError(
            "local embeddings resume their own index but do not support --reuse-from"
        )
    settings = read_user_profile()
    if settings.embeddings != "ollama":
        raise ValueError(
            "local index embedding requires features.embeddings = 'ollama'"
        )
    connection = _connect(directory)
    stopped = False
    previous = signal.getsignal(signal.SIGTERM)

    def request_stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    written = used_tokens = 0
    try:
        pending = list(_pending(connection, roles))
        papers = list(dict.fromkeys(row["doc_id"] for row in pending))
        estimate = EmbeddingEstimate(len(pending), 0, len(pending), 0, 0.0)
        active = provider or (
            OllamaProvider(settings.ollama_url, timeout=120) if pending else None
        )
        emit(
            f"local embedding model={MODEL} pending_chunks={len(pending)} spend_eur=0.000000"
        )
        for number, doc_id in enumerate(papers, 1):
            if stopped:
                break
            rows = [row for row in pending if row["doc_id"] == doc_id]
            vectors = []
            paper_tokens = 0
            for offset in range(0, len(rows), 16):
                batch = rows[offset : offset + 16]
                values, tokens = active([row["text"] for row in batch])
                vectors.extend(values)
                used_tokens += tokens
                paper_tokens += tokens
                emit(
                    f"local embedding progress paper={number}/{len(papers)} chunks={min(offset + 16, len(rows))}/{len(rows)}"
                )
            connection.execute("BEGIN IMMEDIATE")
            try:
                for row, vector in zip(rows, vectors, strict=True):
                    value = np.asarray(vector, dtype="<f4")
                    if value.shape != (1024,) or not np.isfinite(value).all():
                        raise ValueError("local embedding must have 1024 finite values")
                    norm = float(np.linalg.norm(value))
                    if norm == 0:
                        raise ValueError("local embedding must have nonzero norm")
                    value /= norm
                    connection.execute(
                        "INSERT INTO vectors(chunk_rowid,embedding) VALUES(?,?)",
                        (row["rowid"], value.tobytes()),
                    )
                    connection.execute(
                        "UPDATE chunks SET vector_model=? WHERE rowid=?",
                        (MODEL, row["rowid"]),
                    )
                connection.execute(
                    "UPDATE documents SET state='indexed' WHERE doc_id=?", (doc_id,)
                )
                old = connection.execute(
                    "SELECT value FROM meta WHERE key='local_embedding_input_tokens'"
                ).fetchone()
                cumulative = (json.loads(old[0]) if old else 0) + paper_tokens
                connection.execute(
                    "INSERT INTO meta(key,value) VALUES('local_embedding_input_tokens',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (json.dumps(cumulative),),
                )
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            written += len(rows)
        return EmbeddingReport(estimate, written, 0, used_tokens, 0.0, stopped, 0, 0.0)
    finally:
        signal.signal(signal.SIGTERM, previous)
        connection.close()
