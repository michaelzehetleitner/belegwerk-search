"""float32 → int8: the same content in a smaller profile, without paying to embed."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .schema import (
    PROFILES,
    V4_INT8_PROFILE_ID,
    _directory_bytes,
    connect_index,
)
from .store import INDEX_DIMS


@dataclass(frozen=True)
class RequantizeReport:
    operation: str
    wall_seconds: float
    chunks_written: int
    vectors_written: int
    index_bytes: int
    source_bytes: int
    spend_eur: float = 0.0


def _quantize_int8(vector: bytes) -> bytes:
    values = np.frombuffer(vector, dtype="<f4")
    if values.shape != (INDEX_DIMS,) or not np.all(np.isfinite(values)):
        raise ValueError("source vector is not a finite float32[1024]")
    norm = float(np.linalg.norm(values))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("source vector has zero norm")
    # Banked vectors are already unit-normalized; normalize once more to make the
    # conversion robust to float32 rounding without changing its intended scale.
    quantized = np.rint(values / norm * 127.0).astype(np.int8)
    return quantized.tobytes()


def requantize_index(
    source_dir: str | Path, destination_dir: str | Path
) -> RequantizeReport:
    """Copy a float32 profile into an exact-content int8 profile without embedding."""
    started = time.monotonic()
    source = Path(source_dir).expanduser().resolve()
    destination = Path(destination_dir).expanduser().resolve()
    if (
        not (source / "index.sqlite").is_file()
        or not (source / "profile.json").is_file()
    ):
        raise FileNotFoundError(
            "--from must be a profile directory with index.sqlite and profile.json"
        )
    if destination.exists():
        raise ValueError(f"--to already exists: {destination}")
    if destination.name != V4_INT8_PROFILE_ID:
        raise ValueError(f"--to directory must be named {V4_INT8_PROFILE_ID!r}")
    try:
        source_profile = json.loads(
            (source / "profile.json").read_text(encoding="utf-8")
        )
        source_spec = source_profile["profile"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid source profile: {exc}") from exc
    if source_spec.get("vector_dtype") != "float32":
        raise ValueError("--from must have profile vector_dtype 'float32'")
    if source_spec.get("dims_stored") != INDEX_DIMS:
        raise ValueError(f"--from must store {INDEX_DIMS} dimensions")

    destination.mkdir(parents=True)
    target = connect_index(destination, create=True, profile_id=V4_INT8_PROFILE_ID)
    source_connection = connect_index(source, read_only=True)
    try:
        for table, columns in (
            ("documents", "*"),
            ("chunks", "*"),
            ("bibliography", "*"),
            ("page_ranges", "*"),
        ):
            rows = source_connection.execute(f"SELECT {columns} FROM {table}")
            names = [column[0] for column in rows.description]
            placeholders = ",".join("?" for _ in names)
            target.executemany(
                f"INSERT INTO {table}({','.join(names)}) VALUES ({placeholders})", rows
            )
        vectors = source_connection.execute(
            "SELECT chunk_rowid,embedding FROM vectors ORDER BY chunk_rowid"
        )
        written = 0
        for row in vectors:
            target.execute(
                "INSERT INTO vectors(chunk_rowid,embedding) VALUES (?,vec_int8(?))",
                (row[0], _quantize_int8(bytes(row[1]))),
            )
            written += 1
        target.executemany(
            "INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            source_connection.execute("SELECT key,value FROM meta"),
        )
        target.execute(
            "INSERT INTO meta(key,value) VALUES('profile_id',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (V4_INT8_PROFILE_ID,),
        )
        target.commit()
        chunks = int(target.execute("SELECT count(*) FROM chunks").fetchone()[0])
    except BaseException:
        target.rollback()
        raise
    finally:
        source_connection.close()
        target.close()
    report = RequantizeReport(
        "requantize",
        time.monotonic() - started,
        chunks,
        written,
        _directory_bytes(destination),
        _directory_bytes(source),
    )
    source_profile["profile_id"] = V4_INT8_PROFILE_ID
    source_profile["profile"] = PROFILES[V4_INT8_PROFILE_ID]
    source_profile["spend_eur"] = 0.0
    source_profile["last_build"] = asdict(report)
    (destination / "profile.json").write_text(
        json.dumps(source_profile, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (destination / "build.log").write_text(
        "requantize "
        + " ".join(f"{key}={value}" for key, value in asdict(report).items())
        + "\n",
        encoding="utf-8",
    )
    return RequantizeReport(
        **{**asdict(report), "index_bytes": _directory_bytes(destination)}
    )
