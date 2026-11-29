"""Measure Contract-B query latency (T4) and cold index opening (T5)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Protocol

import tiktoken

from belegwerk_search._env import load_openai_api_key

DEFAULT_SEED = 20260821
DEFAULT_SAMPLE_SIZE = 50
DEFAULT_LIMIT = 20
MODEL = "text-embedding-3-large"
INPUT_USD_PER_MILLION_TOKENS = 0.13
LEXICAL_GATE_MS = 100.0
SEMANTIC_GATE_MS = 1_500.0
HYBRID_GATE_MS = 1_800.0
COLD_OPEN_GATE_SECONDS = 2.0


class SearchIndex(Protocol):
    """Small surface used by the gate runner, making it straightforward to fake."""

    _last_query_metrics: object

    def search(
        self, query: str, *, mode: str, limit: int = DEFAULT_LIMIT
    ) -> Sequence[object]: ...


@dataclass(frozen=True)
class ModeReport:
    latencies_ms: tuple[float, ...]
    p50_ms: float
    gate_ms: float
    passed: bool
    input_tokens: int
    spend_usd: float


@dataclass(frozen=True)
class ColdOpenReport:
    seconds: float
    gate_seconds: float
    passed: bool


@dataclass(frozen=True)
class GateReport:
    sample_size: int
    seed: int
    limit: int
    cold_open: ColdOpenReport
    lexical: ModeReport
    semantic: ModeReport
    hybrid: ModeReport
    estimated_provider_input_tokens: int
    spend_ceiling_usd: float
    input_tokens: int
    spend_usd: float
    price_usd_per_million_tokens: float
    passed: bool


def _database_path(index_path: str | Path) -> Path:
    path = Path(index_path).expanduser().resolve()
    if path.is_dir():
        path /= "index.sqlite"
    if not path.is_file():
        raise FileNotFoundError(f"index does not exist: {path}")
    return path


def sample_chunk_texts(
    index_path: str | Path,
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> tuple[str, ...]:
    """Select indexed non-empty chunk texts deterministically without a full sort."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    database = _database_path(index_path)
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    try:
        bounds = connection.execute(
            "SELECT min(rowid), max(rowid), count(*) FROM chunks "
            "WHERE length(trim(text)) > 0"
        ).fetchone()
        assert bounds is not None
        minimum, maximum, eligible = bounds
        if eligible < sample_size:
            raise ValueError(
                f"index has {eligible} non-empty chunks; need {sample_size}"
            )

        rng = random.Random(seed)
        chosen: dict[int, str] = {}
        attempts = 0
        max_attempts = sample_size * 20
        while len(chosen) < sample_size and attempts < max_attempts:
            attempts += 1
            probe = rng.randint(int(minimum), int(maximum))
            row = connection.execute(
                "SELECT rowid, text FROM chunks "
                "WHERE rowid >= ? AND length(trim(text)) > 0 ORDER BY rowid LIMIT 1",
                (probe,),
            ).fetchone()
            if row is None:
                row = connection.execute(
                    "SELECT rowid, text FROM chunks "
                    "WHERE length(trim(text)) > 0 ORDER BY rowid LIMIT 1"
                ).fetchone()
            if row is not None:
                chosen.setdefault(int(row[0]), str(row[1]))

        if len(chosen) < sample_size:
            placeholders = ",".join("?" for _ in chosen)
            exclusion = f"AND rowid NOT IN ({placeholders})" if chosen else ""
            parameters = tuple(chosen)
            for rowid, text in connection.execute(
                "SELECT rowid, text FROM chunks WHERE length(trim(text)) > 0 "
                f"{exclusion} ORDER BY rowid",
                parameters,
            ):
                chosen[int(rowid)] = str(text)
                if len(chosen) == sample_size:
                    break
        return tuple(chosen.values())
    finally:
        connection.close()


def estimate_provider_tokens(queries: Sequence[str]) -> int:
    """Estimate tokens for one semantic and one hybrid call per query and warmups."""
    try:
        encoding = tiktoken.encoding_for_model(MODEL)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    embedding_queries = (queries[0], queries[0], *queries, *queries)
    return sum(
        max(1, len(encoding.encode(text, disallowed_special=())))
        for text in embedding_queries
    )


def spend_ceiling(
    estimated_tokens: int,
    *,
    price_usd_per_million_tokens: float = INPUT_USD_PER_MILLION_TOKENS,
) -> float:
    """Return a conservative ceiling, allowing 10% for tokenizer/API accounting drift."""
    if estimated_tokens < 0 or price_usd_per_million_tokens < 0:
        raise ValueError("tokens and price must not be negative")
    return estimated_tokens * 1.1 * price_usd_per_million_tokens / 1_000_000


def _metrics_mapping(value: object) -> Mapping[str, Any]:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Mapping):
        return value
    return {
        "input_tokens": getattr(value, "input_tokens", None),
        "spend_usd": getattr(value, "spend_usd", None),
    }


def _usage(index: SearchIndex, *, provider_required: bool) -> tuple[int, float]:
    value = getattr(index, "_last_query_metrics", None)
    if value is None:
        value = getattr(index, "last_query_metrics", None)
    if callable(value):
        value = value()
    if value is None:
        if provider_required:
            raise RuntimeError("Index did not expose last_query_metrics")
        return 0, 0.0
    metrics = _metrics_mapping(value)
    tokens = metrics.get("input_tokens")
    spend = metrics.get("spend_usd")
    if provider_required and (tokens is None or spend is None):
        raise RuntimeError("last_query_metrics lacks input_tokens or spend_usd")
    token_count = int(tokens or 0)
    spend_usd = float(spend or 0.0)
    if provider_required and (token_count <= 0 or spend_usd <= 0.0):
        raise RuntimeError("provider query reported no input tokens or spend")
    return token_count, spend_usd


def measure_cold_open(
    open_index_fn: Callable[[str | Path], SearchIndex],
    index_path: str | Path,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[SearchIndex, ColdOpenReport]:
    """Time the first index open before any sampling or query warms its database."""
    before_open = clock()
    index = open_index_fn(index_path)
    seconds = clock() - before_open
    return index, ColdOpenReport(
        seconds=seconds,
        gate_seconds=COLD_OPEN_GATE_SECONDS,
        passed=seconds <= COLD_OPEN_GATE_SECONDS,
    )


def _run_mode(
    index: SearchIndex,
    queries: Sequence[str],
    *,
    mode: str,
    limit: int,
    gate_ms: float,
    clock: Callable[[], float],
    progress: Callable[[str, int, int], None] | None = None,
) -> ModeReport:
    provider_required = mode in {"semantic", "hybrid"}
    tokens = 0
    spend = 0.0

    index.search(queries[0], mode=mode, limit=limit)
    call_tokens, call_spend = _usage(index, provider_required=provider_required)
    tokens += call_tokens
    spend += call_spend
    if progress is not None:
        progress(mode, 0, len(queries))

    latencies: list[float] = []
    for done, query in enumerate(queries, start=1):
        started = clock()
        index.search(query, mode=mode, limit=limit)
        latencies.append((clock() - started) * 1_000)
        call_tokens, call_spend = _usage(index, provider_required=provider_required)
        tokens += call_tokens
        spend += call_spend
        if progress is not None and (done % 10 == 0 or done == len(queries)):
            progress(mode, done, len(queries))
    p50 = float(statistics.median(latencies))
    return ModeReport(
        latencies_ms=tuple(latencies),
        p50_ms=p50,
        gate_ms=gate_ms,
        passed=p50 <= gate_ms,
        input_tokens=tokens,
        spend_usd=spend,
    )


def measure_t4_t5(
    open_index_fn: Callable[[str | Path], SearchIndex],
    index_path: str | Path,
    queries: Sequence[str],
    *,
    seed: int = DEFAULT_SEED,
    limit: int = DEFAULT_LIMIT,
    estimated_tokens: int | None = None,
    price_usd_per_million_tokens: float = INPUT_USD_PER_MILLION_TOKENS,
    clock: Callable[[], float] = time.perf_counter,
    cold_open_report: ColdOpenReport | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> GateReport:
    """Measure an unopened index, warm each mode, then time every supplied query."""
    if not queries:
        raise ValueError("queries must not be empty")
    if limit <= 0:
        raise ValueError("limit must be positive")
    index, measured_cold = measure_cold_open(open_index_fn, index_path, clock=clock)
    cold = cold_open_report or measured_cold
    lexical = _run_mode(
        index,
        queries,
        mode="lexical",
        limit=limit,
        gate_ms=LEXICAL_GATE_MS,
        clock=clock,
        progress=progress,
    )
    semantic = _run_mode(
        index,
        queries,
        mode="semantic",
        limit=limit,
        gate_ms=SEMANTIC_GATE_MS,
        clock=clock,
        progress=progress,
    )
    hybrid = _run_mode(
        index,
        queries,
        mode="hybrid",
        limit=limit,
        gate_ms=HYBRID_GATE_MS,
        clock=clock,
        progress=progress,
    )
    token_estimate = estimated_tokens
    if token_estimate is None:
        token_estimate = estimate_provider_tokens(queries)
    total_tokens = lexical.input_tokens + semantic.input_tokens + hybrid.input_tokens
    total_spend = lexical.spend_usd + semantic.spend_usd + hybrid.spend_usd
    return GateReport(
        sample_size=len(queries),
        seed=seed,
        limit=limit,
        cold_open=cold,
        lexical=lexical,
        semantic=semantic,
        hybrid=hybrid,
        estimated_provider_input_tokens=token_estimate,
        spend_ceiling_usd=spend_ceiling(
            token_estimate,
            price_usd_per_million_tokens=price_usd_per_million_tokens,
        ),
        input_tokens=total_tokens,
        spend_usd=total_spend,
        price_usd_per_million_tokens=price_usd_per_million_tokens,
        passed=cold.passed and lexical.passed and semantic.passed and hybrid.passed,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument(
        "--price-usd-per-million-tokens",
        type=float,
        default=INPUT_USD_PER_MILLION_TOKENS,
    )
    parser.add_argument("--max-spend-usd", type=float, default=0.05)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    load_openai_api_key()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is required for live T4 provider calls")

    from belegwerk_search import open_index

    index, cold_open = measure_cold_open(open_index, args.index)
    queries = sample_chunk_texts(
        args.index, sample_size=args.sample_size, seed=args.seed
    )
    token_estimate = estimate_provider_tokens(queries)
    ceiling = spend_ceiling(
        token_estimate,
        price_usd_per_million_tokens=args.price_usd_per_million_tokens,
    )
    print(
        f"pre-call spend ceiling: ${ceiling:.8f} "
        f"({token_estimate} estimated input tokens)",
        file=sys.stderr,
        flush=True,
    )
    if ceiling > args.max_spend_usd:
        raise SystemExit(
            f"refusing live calls: ${ceiling:.8f} exceeds "
            f"--max-spend-usd ${args.max_spend_usd:.8f}"
        )

    progress_started: dict[str, float] = {}

    def emit_progress(mode: str, done: int, total: int) -> None:
        now = time.perf_counter()
        started = progress_started.setdefault(mode, now)
        rate = done / max(now - started, 1e-9)
        eta = (total - done) / rate if rate else float("inf")
        eta_text = f"{eta:.1f}s" if eta != float("inf") else "unknown"
        print(
            f"progress mode={mode} done={done}/{total} rate={rate:.2f} queries/s "
            f"ETA={eta_text}",
            file=sys.stderr,
            flush=True,
        )

    report = measure_t4_t5(
        lambda _path: index,
        args.index,
        queries,
        seed=args.seed,
        limit=args.limit,
        estimated_tokens=token_estimate,
        price_usd_per_million_tokens=args.price_usd_per_million_tokens,
        cold_open_report=cold_open,
        progress=emit_progress,
    )
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
