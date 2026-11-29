"""Generate a complete synthetic Contract-A store without writer-code knowledge."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pypdf import PdfWriter


@dataclass(frozen=True)
class FixtureStore:
    root: Path
    documents: dict[str, str]


def _json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def _ranges_blob(ranges: list[tuple[int, int]]) -> bytes:
    return struct.pack("<I", len(ranges)) + b"".join(
        struct.pack("<QQ", start, end) for start, end in ranges
    )


def _unit_vector(index: int) -> str:
    vector = np.zeros(3_072, dtype="<f4")
    offset = (index * 2) % 1_020
    vector[offset] = 3.0 / 13.0
    vector[offset + 1] = 4.0 / 13.0
    vector[2_048] = 12.0 / 13.0
    return base64.b64encode(vector.tobytes()).decode("ascii")


def _contract_chunk_text(text: str, ranges: list[tuple[int, int]]) -> str:
    marker = re.compile(r"(?m)^\[§\s+([^\]\n]+)\][^\S\n]*(?:\n|$)")
    parts = [marker.sub("", text[start:end]).strip() for start, end in ranges]
    return "\n\n".join(part for part in parts if part)


def _tokens_blob(text: str) -> tuple[int, bytes]:
    records: list[bytes] = []
    page_positions = [0, 0, 0]
    for match in re.finditer(r"\S+", text):
        page = 0 if match.start() < len(text) // 3 else 1
        if match.start() >= 2 * len(text) // 3:
            page = 2
        position = page_positions[page]
        page_positions[page] += 1
        column, line = position % 8, position // 8
        x0 = 20.0 + column * 68.0
        y0 = 32.0 + line * 22.0
        records.append(
            struct.pack(
                "<I4dII",
                page,
                x0,
                y0,
                x0 + min(60.0, 6.0 * len(match.group())),
                y0 + 10.0,
                match.start(),
                len(match.group()),
            )
        )
    return len(records), struct.pack("<4sI", b"BWT1", len(records)) + b"".join(records)


def _span(text: str, value: str, start: int = 0) -> tuple[int, int]:
    found = text.index(value, start)
    return found, found + len(value)


def _schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE text(utf8 BLOB NOT NULL);
        CREATE TABLE structure(
            ordinal INTEGER, record_id TEXT UNIQUE, kind TEXT, text_start INTEGER,
            text_end INTEGER, parent_id TEXT, role TEXT, source TEXT, payload BLOB,
            page_index INTEGER, source_rotate INTEGER, source_media_box BLOB,
            source_crop_box BLOB, parsed_rotate INTEGER, parsed_media_box BLOB,
            parsed_crop_box BLOB
        );
        CREATE TABLE "references"(
            ordinal INTEGER, record_id TEXT, kind TEXT, text_start INTEGER,
            text_end INTEGER, bibliography_entry_id TEXT, payload BLOB
        );
        CREATE TABLE receipt(
            source_sha256 TEXT, route TEXT, parsed_pdf_sha256 TEXT,
            recipe_version TEXT, zotero_library_id TEXT, item_key TEXT,
            attachment_key TEXT, built_at TEXT, quality_verdicts TEXT,
            engine_versions TEXT
        );
        CREATE TABLE tokens(encoding TEXT, token_count INTEGER, packed BLOB);
        CREATE TABLE chunks(
            chunk_id TEXT, ordinal INTEGER, text_start INTEGER, text_end INTEGER,
            text_ranges BLOB, payload BLOB
        );
        CREATE TABLE lean_component_heads(stream_id TEXT, version_id TEXT);
        CREATE TABLE lean_component_versions(stream_id TEXT, version_id TEXT, payload BLOB);
        """
    )


def _paper_text(label: str) -> str:
    return (
        f"{label} evidence synthesis\n\n"
        "Introduction body explains the question with enough ordinary words.\n\n"
        "A list item supplies additional evidence.\n\n"
        "Table 1. Values 10 20.\n\n"
        "Methods\n\n"
        "[§ hidden-marker]\nMethod details span the second page and remain searchable.\n\n"
        "References\n\n"
        "Alpha, A. (2020). First source.\n\n"
        "Beta, B. (2021). Second source."
    )


def _insert_structure(
    connection: sqlite3.Connection, text: str, *, headings: bool
) -> None:
    units = [unit for unit in text.split("\n\n") if unit]
    cursor = 0
    ordinal = 0
    for unit in units:
        start = text.index(unit, cursor)
        end = start + len(unit)
        cursor = end
        page_no = (
            1 if start < len(text) // 3 else 2 if start < 2 * len(text) // 3 else 3
        )
        label = (
            "section_header"
            if unit in {"Methods", "References"} or ordinal == 0
            else "text"
        )
        if unit.startswith("A list"):
            label = "list_item"
        if unit.startswith("Table 1"):
            label = "table"
        payload = {
            "content_layer": "body",
            "item": {
                "label": label,
                "prov": [
                    {
                        "page_no": page_no,
                        "bbox": {
                            "l": 10,
                            "b": 10,
                            "r": 100,
                            "t": 30,
                            "coord_origin": "BOTTOMLEFT",
                        },
                        "charspan": [0, len(unit)],
                    }
                ],
            },
            "source_ref": f"role-{ordinal}",
        }
        connection.execute(
            "INSERT INTO structure VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ordinal,
                f"role-{ordinal}",
                "role",
                start,
                end,
                None,
                label,
                "docling",
                _json(payload),
                page_no - 1,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
        )
        ordinal += 1
    if headings:
        heading_values = (units[0], "Methods", "References")
        for heading_index, value in enumerate(heading_values):
            start, end = _span(text, value)
            level = 1 if heading_index == 0 else 2
            connection.execute(
                "INSERT INTO structure VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    ordinal,
                    f"heading-{heading_index}",
                    "heading",
                    start,
                    end,
                    None,
                    "section_header",
                    "docling",
                    _json({"level": level, "caption": value}),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
            )
            ordinal += 1
    if text:
        table_start, table_end = _span(text, "Table 1. Values 10 20.")
        connection.execute(
            "INSERT INTO structure VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ordinal,
                "table-serialisation-1",
                "table_serialisation",
                table_start,
                table_end,
                None,
                "table",
                "docling",
                _json(
                    {
                        "serialisation": "Table 1.\nRow: Values; 10; 20",
                        "caption": "Table 1",
                        "page_index": 1,
                    }
                ),
                1,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
        )
        ordinal += 1
    for page_index in range(3):
        frame = struct.pack("<4d", 0.0, 0.0, 612.0, 792.0)
        connection.execute(
            "INSERT INTO structure VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ordinal,
                f"frame-{page_index}",
                "page_frame",
                None,
                None,
                None,
                None,
                "pdf",
                _json({"schema": "pdf-page-frame-provenance-v1"}),
                page_index,
                0,
                frame,
                frame,
                0,
                frame,
                frame,
            ),
        )
        ordinal += 1
        connection.execute(
            "INSERT INTO structure VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ordinal,
                f"page-text-{page_index}",
                "page_text",
                None,
                None,
                None,
                None,
                "docling",
                _json({"text": f"page {page_index + 1}"}),
                page_index,
                None,
                None,
                None,
                None,
                None,
                None,
            ),
        )
        ordinal += 1


def _insert_references(connection: sqlite3.Connection, text: str) -> None:
    for ordinal, (entry_id, value, year) in enumerate(
        (
            ("b1", "Alpha, A. (2020). First source.", "2020"),
            ("b2", "Beta, B. (2021). Second source.", "2021"),
        )
    ):
        start, end = _span(text, value)
        payload = {
            "fields": {
                "authors": [value.split(",", 1)[0]],
                "dates": [year],
                "titles": [
                    value.split("). ", 1)[1].rstrip("."),
                    "Fixture Journal",
                ],
                "raw_text": value,
                "identifiers": {"doi": [f"10.1000/fixture.{ordinal + 1}"]},
            },
            "source": "grobid-tei",
            "tei_id": entry_id,
        }
        connection.execute(
            'INSERT INTO "references" VALUES(?,?,?,?,?,?,?)',
            (ordinal, entry_id, "bibliography_entry", start, end, None, _json(payload)),
        )
        marker_start, marker_end = _span(text, year)
        connection.execute(
            'INSERT INTO "references" VALUES(?,?,?,?,?,?,?)',
            (
                ordinal + 2,
                f"c{ordinal + 1}",
                "citation_marker",
                marker_start,
                marker_end,
                entry_id,
                _json({"text": year, "target": f"#{entry_id}"}),
            ),
        )


def _insert_chunks(
    connection: sqlite3.Connection,
    text: str,
    *,
    vectors: bool,
    duplicate_chunks: int = 0,
) -> None:
    title = _span(text, "evidence synthesis")
    methods = _span(text, "Method details span the second page and remain searchable.")
    marker_block = _span(
        text,
        "[§ hidden-marker]\nMethod details span the second page and remain searchable.",
    )
    bibliography = _span(text, "Alpha, A. (2020). First source.")
    definitions = [
        ([title, methods], "retrievable", "body"),
        ([marker_block], "retrievable", "body"),
        ([bibliography], "bibliography_reference", "reference"),
    ]
    definitions.extend(
        ([title], "retrievable", "body") for _ in range(duplicate_chunks)
    )
    vector_entries = []
    for ordinal, (ranges, retrieval_role, node_role) in enumerate(definitions):
        chunk_text = _contract_chunk_text(text, ranges)
        chunk_id = hashlib.sha256(f"{ordinal}:{chunk_text}".encode()).hexdigest()
        payload = {
            "chunking_version": "contract-v3-paragraph-fusion",
            "node_role": node_role,
            "retrieval_role": retrieval_role,
            "scope_label": "fixture",
            "scope_label_source": "classifier",
            "label_source": "docling",
            "section_path": ["fixture"],
            "reference_entry_id": "b1" if retrieval_role == "bibliography" else None,
            "text_sha256": hashlib.sha256(chunk_text.encode()).hexdigest(),
        }
        connection.execute(
            "INSERT INTO chunks VALUES(?,?,?,?,?,?)",
            (
                chunk_id,
                ordinal,
                min(r[0] for r in ranges),
                max(r[1] for r in ranges),
                _ranges_blob(ranges),
                _json(payload),
            ),
        )
        if retrieval_role == "retrievable":
            vector_entries.append(
                {
                    "chunk_id": chunk_id,
                    "embedding_base64": _unit_vector(ordinal),
                    "returned_model": "text-embedding-3-large",
                    "vector_key": f"fixture-{ordinal}",
                    "vector_sha256": "fixture",
                }
            )
    if vectors:
        connection.execute("INSERT INTO lean_component_heads VALUES('vectors','v1')")
        connection.execute(
            "INSERT INTO lean_component_versions VALUES('vectors','v1',?)",
            (
                _json(
                    {
                        "schema": "belegwerk/lean-vector-signal-payload.v2",
                        "chunks_version_id": "chunks-v1",
                        "vectors": vector_entries,
                    }
                ),
            ),
        )


def _write_paper(
    documents: Path,
    label: str,
    *,
    route: str = "native",
    empty: bool = False,
    headings: bool = True,
    item_key: str | None = "ITEM1",
    vectors: bool = True,
    duplicate_chunks: int = 0,
    source_file: tuple[str | None, ...] | None = None,
) -> str:
    """`source_file` = (source_name, source_folder[, source_root]), the receipt
    columns of the A.3 amendment 2026-10-11 (a shorter tuple writes fewer of them);
    None writes the older receipt without any."""
    writer = PdfWriter()
    for _ in range(3):
        writer.add_blank_page(width=612, height=792)
    writer.add_outline_item(f"{label} evidence synthesis", 0)
    output = io.BytesIO()
    writer.write(output)
    source = output.getvalue()
    source_sha = hashlib.sha256(source).hexdigest()
    doc_id = "zot_" + source_sha[:16]
    directory = documents / doc_id
    directory.mkdir()
    (directory / "source.pdf").write_bytes(source)
    text = "" if empty else _paper_text(label)
    connection = sqlite3.connect(directory / "paper.sqlite")
    try:
        _schema(connection)
        connection.execute("INSERT INTO text VALUES(?)", (text.encode("utf-8"),))
        _insert_structure(connection, text, headings=headings and bool(text))
        if text:
            _insert_references(connection, text)
            _insert_chunks(
                connection,
                text,
                vectors=vectors,
                duplicate_chunks=duplicate_chunks,
            )
        token_count, packed = _tokens_blob(text)
        connection.execute(
            "INSERT INTO tokens VALUES('bwt1-le-f64-u32',?,?)",
            (token_count, packed),
        )
        parsed_sha = hashlib.sha256(
            (source + b"parsed") if route == "ocr" else source
        ).hexdigest()
        connection.execute(
            "INSERT INTO receipt VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                source_sha,
                route,
                parsed_sha,
                "v5-attested-compound-hyphens",
                "fixture-library",
                item_key,
                f"ATTACH-{label}",
                f"2026-08-21T12:00:{len(label):02d}+00:00",
                "{}",
                "{}",
            ),
        )
        columns = ("source_name", "source_folder", "source_root")
        for column, value in zip(columns, source_file or (), strict=False):
            connection.execute(f"ALTER TABLE receipt ADD COLUMN {column} TEXT")
            connection.execute(f"UPDATE receipt SET {column}=?", (value,))
        connection.commit()
    finally:
        connection.close()
    return doc_id


def create_fixture_store(
    root: Path, *, extra_plain: int = 0, dominant_chunks: int = 0
) -> FixtureStore:
    root.mkdir(parents=True)
    documents = root / "documents"
    documents.mkdir()
    (documents / ".staging").mkdir()
    (documents / "ignore-me").mkdir()
    manifest = {
        "schema": "belegwerk/lean-paper-store.v1",
        "documents": "documents",
        "store_instance_id": "synthetic-contract-a",
        "unknown_additive_field": True,
    }
    (root / "store-format.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = {
        "plain": _write_paper(documents, "plain", duplicate_chunks=dominant_chunks),
        "ocr": _write_paper(documents, "ocr", route="ocr"),
        "empty_text": _write_paper(documents, "empty", empty=True),
        "no_headings": _write_paper(documents, "no-headings", headings=False),
        "no_item_key": _write_paper(documents, "no-item-key", item_key=None),
        "no_vectors": _write_paper(documents, "no-vectors", vectors=False),
    }
    for index in range(extra_plain):
        result[f"extra_{index:03d}"] = _write_paper(documents, f"extra-{index:03d}")
    return FixtureStore(root, result)
