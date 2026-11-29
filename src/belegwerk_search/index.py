# ruff: noqa: F401 - a re-export hub: the import block below is the list of names
# that callers address on this module, so "unused import" does not apply here.
"""Build and inspect standalone Contract B indexes.

Schema, per-paper rows, progress and requantisation are implemented in separate
modules. Public operations are re-exported here for callers."""

from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import os
import re
import shutil
import signal
import sqlite3
import statistics
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .build.cut_adapter import (
    PaperCut,
    PaperCutFailure,
    cut_paper,
    normalisation_counts,
)
from .build.embedding import DEFAULT_ROLES as DEFAULT_EMBED_ROLES
from .build.embedding import embed_index
from .build.ollama import embed_index_ollama
from .progress import _Progress
from .records import (
    _read_status,
    _signature,
    _unchanged,
    _update_meta_counts,
    _write_failure,
    _write_paper,
    remove_document,
)
from .requantize import RequantizeReport, requantize_index
from .schema import (
    CUT_CONFIGS,
    INDEX_SCHEMA_VERSION,
    PROFILE_ID,
    PROFILES,
    READER_VERSION,
    V4_INT8_PROFILE_ID,
    V4_PROFILE_ID,
    V4_READER_VERSION,
    _build_directory,
    _directory_bytes,
    _reader_version,
    connect_index,
    profile_directory,
    resolve_profile,
)
from .store import (
    PaperData,
    PaperLocation,
    StoreError,
    StoreInfo,
    iter_papers,
    locate_paper,
    read_built_at,
    read_paper,
    read_source_file,
)
from .user_profile import read_user_profile


class BuildInterrupted(RuntimeError):
    """A termination signal stopped a build at a paper boundary or rolled it back."""


@dataclass(frozen=True)
class BuildReport:
    operation: str
    wall_seconds: float
    papers_total: int
    papers_attempted: int
    papers_indexed: int
    papers_failed: int
    papers_skipped: int
    papers_removed: int
    chunks_written: int
    vectors_written: int
    index_bytes: int
    spend_eur: float = 0.0
    cut_median_ms: float | None = None
    cut_p95_ms: float | None = None
    chunks_per_paper: float | None = None
    outline_sources: dict[str, int] | None = None
    receipt_counts: dict[str, int] | None = None
    normalisation_counts: dict[str, int] | None = None
    degradation_counts: dict[str, int] | None = None
    metadata_filled: int = 0
    metadata_missing: int = 0


@dataclass(frozen=True)
class _PreparedPaper:
    paper: PaperData
    cut_result: PaperCut | None = None
    cut_error: Exception | None = None
    normalisation_counts: dict[str, int] | None = None
    cut_ms: float = 0.0


def _read_worker(location: PaperLocation, profile_id: str) -> _PreparedPaper:
    delay = float(os.environ.get("BW_SEARCH_TEST_DELAY_SECONDS", "0"))
    if delay:
        time.sleep(delay)
    paper = read_paper(location, legacy=profile_id == PROFILE_ID)
    if profile_id == PROFILE_ID:
        return _PreparedPaper(paper)
    source_pdf = location.directory / "source.pdf"
    started = time.perf_counter()
    try:
        result = cut_paper(paper, source_pdf, CUT_CONFIGS[profile_id].domain)
    except PaperCutFailure as exc:
        return _PreparedPaper(
            paper,
            cut_error=exc.cause,
            normalisation_counts=exc.normalisation_counts,
            cut_ms=(time.perf_counter() - started) * 1_000,
        )
    except Exception as exc:  # noqa: BLE001 - preserve a per-paper cutter failure
        return _PreparedPaper(
            paper,
            cut_error=exc,
            normalisation_counts=normalisation_counts(paper),
            cut_ms=(time.perf_counter() - started) * 1_000,
        )
    return _PreparedPaper(
        paper,
        cut_result=result,
        normalisation_counts=result.normalisation_counts,
        cut_ms=(time.perf_counter() - started) * 1_000,
    )


def _process_result(
    connection: sqlite3.Connection,
    location: PaperLocation,
    result: _PreparedPaper | Exception,
    built_at: str | None,
    reader_version: str,
) -> tuple[int, int, bool]:
    if isinstance(result, Exception):
        _write_failure(connection, location, result, built_at, reader_version)
        return 0, 0, True
    if result.cut_error is not None:
        _write_failure(connection, location, result.cut_error, built_at, reader_version)
        return 0, 0, True
    try:
        chunks, vectors = _write_paper(
            connection,
            result.paper,
            result.cut_result.result if result.cut_result is not None else None,
            reader_version,
        )
    except BuildInterrupted:
        raise
    except Exception as exc:  # noqa: BLE001 - every per-paper failure becomes a row
        _write_failure(connection, location, exc, built_at, reader_version)
        return 0, 0, True
    return chunks, vectors, False


def _read_sequential(
    work: list[tuple[PaperLocation, str | None]],
    profile_id: str,
) -> Iterable[tuple[PaperLocation, str | None, _PreparedPaper | Exception]]:
    for location, built_at in work:
        try:
            yield location, built_at, _read_worker(location, profile_id)
        except BuildInterrupted:
            raise
        except Exception as exc:  # noqa: BLE001 - every per-paper failure becomes a row
            yield location, built_at, exc


def _read_parallel(
    work: list[tuple[PaperLocation, str | None]],
    workers: int,
    progress: _Progress,
    profile_id: str,
) -> Iterable[tuple[PaperLocation, str | None, _PreparedPaper | Exception]]:
    context = multiprocessing.get_context("spawn")
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=context
    )
    work_iterator = iter(work)
    futures: dict[
        concurrent.futures.Future[_PreparedPaper], tuple[PaperLocation, str | None]
    ] = {}

    def fill_futures() -> None:
        while len(futures) < workers * 2:
            try:
                location, built_at = next(work_iterator)
            except StopIteration:
                return
            futures[executor.submit(_read_worker, location, profile_id)] = (
                location,
                built_at,
            )

    fill_futures()
    try:
        while futures:
            done, _ = concurrent.futures.wait(
                futures,
                timeout=30.0,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            if not done:
                progress.heartbeat()
                continue
            for future in done:
                location, built_at = futures.pop(future)
                try:
                    result: _PreparedPaper | Exception = future.result()
                except Exception as exc:  # noqa: BLE001 - worker failures are per-paper
                    result = exc
                yield location, built_at, result
                fill_futures()
    finally:
        for future in futures:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)


def _write_profile(
    index_dir: Path, store: StoreInfo, report: BuildReport, profile_id: str
) -> None:
    payload = {
        "profile_id": profile_id,
        "profile": PROFILES[profile_id],
        "store_root": str(store.root),
        "store_schema": store.schema,
        "store_instance_id": store.store_instance_id,
        "spend_eur": report.spend_eur,
        "last_build": asdict(report),
    }
    temporary = index_dir / "profile.json.tmp"
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(index_dir / "profile.json")


def _logger(index_dir: Path) -> Callable[[str], None]:
    log_path = index_dir / "build.log"

    def emit(message: str) -> None:
        line = f"{datetime.now(UTC).isoformat()} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    return emit


def build_index(
    store: StoreInfo,
    index_root: str | Path,
    profile_id: str,
    *,
    workers: int = 1,
    prune: bool = False,
    force_doc_ids: set[str] | None = None,
    only_doc_ids: set[str] | None = None,
    operation: str = "build",
    no_embed: bool = False,
    embed: bool = False,
    max_spend_eur: float | None = None,
    reuse_from: str | Path | None = None,
    embed_roles: tuple[str, ...] = DEFAULT_EMBED_ROLES,
    zotero_sqlite: str | Path | None = None,
    file_metadata: bool = False,
) -> tuple[Path, BuildReport]:
    profile_id = resolve_profile(profile_id)
    if no_embed and embed:
        raise ValueError("choose either --no-embed or --embed")
    if profile_id in CUT_CONFIGS and not (no_embed or embed):  # spend is never implied
        raise ValueError(f"profile {profile_id} requires --no-embed or --embed")
    local_embedding = PROFILES[profile_id].get("embed_provider") == "ollama"
    if embed and local_embedding != (read_user_profile().embeddings == "ollama"):
        raise ValueError(
            "index embedding model differs from the selected provider; choose its matching index"
        )
    if embed and not local_embedding and max_spend_eur is None:
        raise ValueError("--embed requires --max-spend-eur")
    if embed and (
        (
            max_spend_eur is not None
            and (not math.isfinite(max_spend_eur) or max_spend_eur < 0)
        )
        or not embed_roles
    ):
        raise ValueError("embedding spend ceiling and roles must be valid")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    started = time.monotonic()
    index_dir = _build_directory(index_root, store, profile_id)
    connection = connect_index(index_dir, create=True, profile_id=profile_id)
    emit = _logger(index_dir)
    if embed and local_embedding:
        emit(f"local embedding preflight profile={profile_id} spend_eur=0.000000")
    elif embed:
        emit(
            f"spend preflight profile={profile_id} ceiling_eur={max_spend_eur:.6f} "
            "estimate=tiktoken-before-provider"
        )
    else:
        emit(
            f"spend estimate spend_eur=0.000000 profile={profile_id} "
            f"source={'legacy-vectors' if profile_id == PROFILE_ID else 'cut-only'}"
        )
    interval_seconds = float(
        os.environ.get("BW_SEARCH_PROGRESS_INTERVAL_SECONDS", "30")
    )
    if interval_seconds <= 0:
        raise ValueError("progress interval must be positive")
    if only_doc_ids is None:
        discovery = _Progress(0, emit, interval_seconds)
        try:
            all_locations = list(iter_papers(store))
        finally:
            discovery.close()
    else:
        all_locations = [locate_paper(store, doc_id) for doc_id in sorted(only_doc_ids)]
    emit(f"scan done=0/{len(all_locations)} rate=0.00 papers/s ETA=unknown")
    scan_started = scan_last = time.monotonic()
    work: list[tuple[PaperLocation, str | None]] = []
    reader_version = _reader_version(profile_id)
    skipped = 0
    discovered_ids = {location.doc_id for location in all_locations}
    for scan_done, location in enumerate(all_locations, start=1):
        try:
            built_at: str | None = read_built_at(location)
        except StoreError:
            built_at = None
        current = _signature(connection, location.doc_id)
        forced = force_doc_ids is not None and location.doc_id in force_doc_ids
        if not forced and _unchanged(current, location, built_at, reader_version):
            skipped += 1
        else:
            work.append((location, built_at))
        now = time.monotonic()
        if now - scan_last >= interval_seconds or scan_done == len(all_locations):
            rate = scan_done / max(now - scan_started, 1e-9)
            eta = (len(all_locations) - scan_done) / rate if rate else 0.0
            emit(
                f"scan done={scan_done}/{len(all_locations)} rate={rate:.2f} papers/s "
                f"ETA={eta:.1f}s"
            )
            scan_last = now
    removed = 0
    if prune and only_doc_ids is None:
        indexed_ids = {
            row[0]
            for row in connection.execute("SELECT doc_id FROM documents").fetchall()
        }
        for doc_id in sorted(indexed_ids - discovered_ids):
            removed += int(remove_document(connection, doc_id))
    progress = _Progress(len(work), emit, interval_seconds)
    indexed = failed = chunks_written = vectors_written = 0
    cut_times: list[float] = []
    outline_sources: dict[str, int] = {}
    receipt_counts: dict[str, int] = {}
    normalisation_counts: dict[str, int] = {}
    degradation_counts: dict[str, int] = {}
    old_sigterm = signal.getsignal(signal.SIGTERM)

    def stop_on_sigterm(_signum: int, _frame: object) -> None:
        raise BuildInterrupted("received SIGTERM")

    signal.signal(signal.SIGTERM, stop_on_sigterm)
    try:
        reader: Iterable[tuple[PaperLocation, str | None, _PreparedPaper | Exception]]
        if workers == 1:
            reader = _read_sequential(work, profile_id)
        else:
            reader = _read_parallel(work, min(workers, 4), progress, profile_id)
        for location, built_at, result in reader:
            if (
                isinstance(result, _PreparedPaper)
                and result.normalisation_counts is not None
            ):
                cut_times.append(result.cut_ms)
                for key, value in result.normalisation_counts.items():
                    normalisation_counts[key] = normalisation_counts.get(key, 0) + int(
                        value
                    )
            if isinstance(result, _PreparedPaper) and result.cut_result is not None:
                receipt = result.cut_result.receipt
                outline_sources[receipt.outline_source] = (
                    outline_sources.get(receipt.outline_source, 0) + 1
                )
                for key, value in receipt.counts.items():
                    receipt_counts[key] = receipt_counts.get(key, 0) + int(value)
                for chunk in result.cut_result.chunks:
                    for flag in chunk.flags:
                        if flag.startswith("degraded:"):
                            degradation_counts[flag] = (
                                degradation_counts.get(flag, 0) + 1
                            )
            chunks, vectors, did_fail = _process_result(
                connection, location, result, built_at, reader_version
            )
            chunks_written += chunks
            vectors_written += vectors
            failed += int(did_fail)
            indexed += int(not did_fail)
            progress.tick(force=progress.done + 1 == len(work))
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)
        progress.close()
        _update_meta_counts(connection)
        connection.close()
    p95 = (
        None
        if not cut_times
        else (
            cut_times[0]
            if len(cut_times) == 1
            else statistics.quantiles(cut_times, n=100, method="inclusive")[94]
        )
    )
    report = BuildReport(
        operation,
        time.monotonic() - started,
        len(all_locations),
        len(work),
        indexed,
        failed,
        skipped,
        removed,
        chunks_written,
        vectors_written,
        _directory_bytes(index_dir),
        cut_median_ms=statistics.median(cut_times) if cut_times else None,
        cut_p95_ms=p95,
        chunks_per_paper=chunks_written / indexed if indexed else None,
        outline_sources=outline_sources or None,
        receipt_counts=receipt_counts or None,
        normalisation_counts=normalisation_counts or None,
        degradation_counts=degradation_counts or None,
    )
    if embed:
        run_embedding = embed_index_ollama if local_embedding else embed_index
        embedding = run_embedding(
            index_dir,
            max_spend_eur=max_spend_eur,
            reuse_from=reuse_from,
            roles=embed_roles,
            emit=emit,
        )
        connection = connect_index(index_dir)
        try:
            _update_meta_counts(connection)
        finally:
            connection.close()
        report = BuildReport(
            **{
                **asdict(report),
                "wall_seconds": time.monotonic() - started,
                "vectors_written": report.vectors_written + embedding.vectors_written,
                "spend_eur": embedding.cumulative_spend_eur,
                "index_bytes": _directory_bytes(index_dir),
            }
        )
        if embedding.interrupted:
            raise BuildInterrupted(
                "received SIGTERM after committing current paper vectors"
            )
    filled = 0
    if zotero_sqlite:
        filled = _fill_metadata(index_dir, zotero_sqlite, emit)
    elif file_metadata:
        filled = _fill_file_metadata(index_dir, store, emit)
    connection = connect_index(index_dir)
    try:
        missing = connection.execute(
            "SELECT count(*) FROM documents WHERE item_key IS NOT NULL AND title IS NULL"
        ).fetchone()[0]
    finally:
        connection.close()
    report = BuildReport(
        **{**asdict(report), "metadata_filled": filled, "metadata_missing": missing}
    )
    if missing and not file_metadata:  # a files build has no Zotero to point at
        emit(
            f"metadata missing for {missing} papers with an item key (--zotero-sqlite)"
        )
    _write_profile(index_dir, store, report, profile_id)
    report = BuildReport(
        **{**asdict(report), "index_bytes": _directory_bytes(index_dir)}
    )
    emit(
        "summary " + " ".join(f"{key}={value}" for key, value in asdict(report).items())
    )
    for _ in range(3):
        measured_bytes = _directory_bytes(index_dir)
        report = BuildReport(**{**asdict(report), "index_bytes": measured_bytes})
        _write_profile(index_dir, store, report, profile_id)
        if _directory_bytes(index_dir) == measured_bytes:
            break
    return index_dir, report


def _fill_metadata(
    index_dir: Path, zotero_sqlite: str | Path, emit: Callable[[str], None]
) -> int:
    """Fill metadata from a private copy of zotero.sqlite; never opens the live file."""
    from .metadata import import_zotero_metadata

    source = Path(zotero_sqlite).expanduser()
    snapshot = index_dir / "zotero-snapshot.sqlite"
    shutil.copyfile(source, snapshot)
    try:
        report = import_zotero_metadata(index_dir, snapshot)
    finally:
        snapshot.unlink(missing_ok=True)
    emit(
        f"metadata filled documents={report.updated_documents} "
        f"matched={report.matched_items} unmatched={report.unmatched_items} "
        f"source={source}"
    )
    return int(report.updated_documents)


def _fill_file_metadata(
    index_dir: Path, store: StoreInfo, emit: Callable[[str], None]
) -> int:
    """`metadata_source = "files"` (F.3): title = file name without extension,
    collection = "<intake root name>/<folder>" (or the non-empty part), no authors or
    year. Every document is rewritten, so a rebuild names papers indexed before."""
    connection = connect_index(index_dir)
    try:
        updates: list[tuple[str | None, str, str]] = []
        for row in connection.execute("SELECT doc_id FROM documents").fetchall():
            try:
                name, folder, root = read_source_file(locate_paper(store, row[0]))
            except StoreError:
                name = folder = root = None
            title = re.sub(r"\.[A-Za-z][A-Za-z0-9]{0,4}$", "", name or "").strip()
            place = "/".join(part for part in (Path(root or "").name, folder) if part)
            collections = json.dumps([place] if place else [], ensure_ascii=False)
            updates.append((title or None, collections, row[0]))
        with connection:
            connection.executemany(
                "UPDATE documents SET title=?, authors_json='[]', year=NULL, "
                "collections_json=?, venue=NULL, doi=NULL, pages=NULL WHERE doc_id=?",
                updates,
            )
    finally:
        connection.close()
    named = sum(title is not None for title, _, _ in updates)
    emit(
        f"metadata filled documents={named} unnamed={len(updates) - named} source=files"
    )
    return named


def remove_from_index(index_dir: str | Path, doc_id: str) -> BuildReport:
    started = time.monotonic()
    directory = Path(index_dir).resolve()
    connection = connect_index(directory)
    try:
        removed = int(remove_document(connection, doc_id))
        _update_meta_counts(connection)
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        connection.close()
    return BuildReport(
        "remove",
        time.monotonic() - started,
        1,
        1,
        0,
        0,
        0,
        removed,
        0,
        0,
        _directory_bytes(directory),
    )


def status_data(index_dir: str | Path, *, refresh: bool = False) -> dict[str, object]:
    """`Index.status()` as a dict; this one may write, so it also refreshes the cache."""
    directory = Path(index_dir).resolve()
    connection = connect_index(directory)
    try:
        cached = connection.execute(
            "SELECT 1 FROM meta WHERE key='status_counts'"
        ).fetchone()
        if refresh or cached is None:
            _update_meta_counts(connection)
        status = _read_status(connection, directory)
    finally:
        connection.close()
    status["bytes"] = _directory_bytes(directory)  # measured closed: no WAL file
    if isinstance(status["last_build"], dict):
        status["last_build"]["index_bytes"] = status["bytes"]
    return status
