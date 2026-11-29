"""Map Contract-A reader data onto the public Contract-C cutter API."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from belegwerk_cutter import (
    BibliographyEntry,
    Chunk,
    CitationMarker,
    CutConfig,
    CutInput,
    CutResult,
    HeadingCandidate,
    PageBox,
    Table,
    Unit,
    WordBox,
    cut,
)
from pypdf import PdfReader

from ..store import PaperData

logging.getLogger("pypdf").setLevel(
    logging.ERROR
)  # repaired-object chatter floods logs

_LABELS = {
    "text": "paragraph",
    "list_item": "list_item",
    "section_header": "title",
    "caption": "caption",
    "footnote": "footnote",
    "formula": "formula",
    "table": "table",
    "code": "code",
    "picture": "picture",
    "page_header": "page_header",
    "page_footer": "page_footer",
}


@dataclass(frozen=True)
class PaperCut:
    """A cutter result plus the Contract-A partition accounting."""

    result: CutResult
    normalisation_counts: dict[str, int]

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self.result.chunks

    @property
    def receipt(self):
        return self.result.receipt


class PaperCutFailure(ValueError):
    """Carry adapter counts while preserving the cutter's original exception."""

    def __init__(self, cause: Exception, normalisation_counts: dict[str, int]):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.cause = cause
        self.normalisation_counts = normalisation_counts


def _subtract(
    start: int, end: int, owners: tuple[tuple[int, int], ...]
) -> tuple[list[tuple[int, int]], int]:
    pieces = [(start, end)]
    clips = 0
    for owner_start, owner_end in owners:
        next_pieces: list[tuple[int, int]] = []
        changed = False
        for piece_start, piece_end in pieces:
            if owner_end <= piece_start or owner_start >= piece_end:
                next_pieces.append((piece_start, piece_end))
                continue
            changed = True
            if piece_start < owner_start:
                next_pieces.append((piece_start, owner_start))
            if owner_end < piece_end:
                next_pieces.append((owner_end, piece_end))
        clips += int(changed)
        pieces = next_pieces
        if not pieces:
            break
    return pieces, clips


def _owned_ranges(
    ranges: list[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        elif end > merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
    return tuple(merged)


def _normalised_partition(
    paper: PaperData,
) -> tuple[
    tuple[Unit, ...],
    tuple[BibliographyEntry, ...],
    tuple[Table, ...],
    dict[str, int],
]:
    counts = {
        "dropped_contained": 0,
        "clipped_partial": 0,
        "clipped_bibliography": 0,
        "clipped_table": 0,
        "clipped_by_table": 0,
        "outline_unreadable": 0,
    }

    units: list[Unit] = []
    cursor = -1
    roles = sorted(
        (role for role in paper.roles if role.source == "docling"),
        key=lambda role: (role.start, -role.end),
    )
    for role in roles:
        if role.end <= cursor:
            counts["dropped_contained"] += 1
            continue
        start = role.start
        if start < cursor:
            start = cursor
            counts["clipped_partial"] += 1
        units.append(
            Unit(start, role.end, _LABELS.get(role.label, "other"), role.pages)
        )
        cursor = role.end

    ranged_bibliography = sorted(
        (
            entry
            for entry in paper.bibliography
            if entry.text_start is not None and entry.text_end is not None
        ),
        key=lambda entry: (entry.text_start, -entry.text_end),
    )
    bibliography: list[BibliographyEntry] = []
    cursor = -1
    for entry in ranged_bibliography:
        assert entry.text_start is not None and entry.text_end is not None
        if entry.text_end <= cursor:
            counts["clipped_bibliography"] += 1
            continue
        start = entry.text_start
        if start < cursor:
            start = cursor
            counts["clipped_bibliography"] += 1
        bibliography.append(BibliographyEntry(entry.entry_id, start, entry.text_end))
        cursor = entry.text_end
    bibliography.extend(
        BibliographyEntry(entry.entry_id, None, None)
        for entry in paper.bibliography
        if entry.text_start is None or entry.text_end is None
    )

    ranged_tables = sorted(
        (
            table
            for table in paper.tables
            if table.start is not None and table.end is not None
        ),
        key=lambda table: (table.start, -table.end),
    )
    tables: list[Table] = []
    cursor = -1
    for table in ranged_tables:
        assert table.start is not None and table.end is not None
        if table.end <= cursor:
            counts["clipped_table"] += 1
            continue
        start = table.start
        if start < cursor:
            start = cursor
            counts["clipped_table"] += 1
        tables.append(
            Table(start, table.end, table.serialisation, table.caption, table.page)
        )
        cursor = table.end
    tables.extend(
        Table(None, None, table.serialisation, table.caption, table.page)
        for table in paper.tables
        if table.start is None or table.end is None
    )
    table_ranges = tuple(
        (table.start, table.end)
        for table in tables
        if table.start is not None and table.end is not None
    )
    table_clipped_bibliography: list[BibliographyEntry] = []
    for entry in bibliography:
        if entry.start is None or entry.end is None:
            table_clipped_bibliography.append(entry)
            continue
        overlaps_table = any(
            table_start < entry.end and table_end > entry.start
            for table_start, table_end in table_ranges
        )
        if overlaps_table:
            counts["clipped_by_table"] += 1
        else:
            table_clipped_bibliography.append(entry)
    bibliography = table_clipped_bibliography
    bibliography_ranges = _owned_ranges(
        [
            (entry.start, entry.end)
            for entry in bibliography
            if entry.start is not None and entry.end is not None
        ]
    )

    partitioned_units: list[Unit] = []
    for unit in units:
        pieces, clips = _subtract(unit.start, unit.end, table_ranges)
        counts["clipped_by_table"] += clips
        for start, end in pieces:
            body_pieces, bibliography_clips = _subtract(start, end, bibliography_ranges)
            counts["clipped_bibliography"] += bibliography_clips
            partitioned_units.extend(
                Unit(piece_start, piece_end, unit.label, unit.pages)
                for piece_start, piece_end in body_pieces
            )
    return tuple(partitioned_units), tuple(bibliography), tuple(tables), counts


def normalisation_counts(paper: PaperData) -> dict[str, int]:
    """Return Contract-A partition counters without invoking the cutter."""
    return _normalised_partition(paper)[3]


def _pdf_outline(path: Path) -> tuple[tuple[HeadingCandidate, ...], int]:
    if path.is_symlink() or not path.is_file():
        return (), 1
    try:
        reader = PdfReader(path, strict=False)
        outline = reader.outline
    except Exception:  # noqa: BLE001 - Contract A makes unreadable outlines data
        return (), 1
    result: list[HeadingCandidate] = []

    def visit(items: list, level: int) -> None:
        for item in items:
            if isinstance(item, list):
                visit(item, level + 1)
                continue
            title = getattr(item, "title", None)
            if not isinstance(title, str):
                continue
            try:
                page = reader.get_destination_page_number(item)
            except Exception:  # noqa: BLE001 - malformed outline entry is unanchored data
                page = None
            result.append(
                HeadingCandidate(
                    "pdf_outline",
                    title,
                    level,
                    None,
                    None,
                    page if isinstance(page, int) and page >= 0 else None,
                    None,
                )
            )

    visit(outline, 1)
    return tuple(result), 0


def _adapt(paper: PaperData, source_pdf: Path) -> tuple[CutInput, dict[str, int]]:
    """Build the complete plain Contract-C input without touching store state."""
    units, bibliography, tables, counts = _normalised_partition(paper)
    pdf_headings, outline_unreadable = _pdf_outline(source_pdf)
    counts["outline_unreadable"] = outline_unreadable
    headings = (
        tuple(
            HeadingCandidate(
                heading.source,
                heading.text,
                heading.level,
                heading.start,
                heading.end,
                heading.page,
                heading.coords_raw,
            )
            for heading in paper.headings
        )
        + pdf_headings
    )
    return CutInput(
        paper.doc_id,
        paper.text,
        units,
        headings,
        bibliography,
        tuple(
            CitationMarker(c.text_start, c.text_end, c.bibliography_entry_id)
            for c in paper.citations
        ),
        tables,
        tuple(PageBox(p.page, p.media_box, p.rotate) for p in paper.pages),
        tuple(
            WordBox(w.page, w.x0, w.y0, w.x1, w.y1, w.text_offset, w.text_length)
            for w in paper.words
        ),
    ), counts


def to_cut_input(paper: PaperData, source_pdf: Path) -> CutInput:
    return _adapt(paper, source_pdf)[0]


def cut_paper(paper: PaperData, source_pdf: Path, domain: str = "research") -> PaperCut:
    """`domain` is the profile's `domain.variant` (Contract C amendment 2026-10-11)."""
    cutter_input, counts = _adapt(paper, source_pdf)
    try:
        return PaperCut(cut(cutter_input, CutConfig(domain=domain)), counts)
    except Exception as exc:
        raise PaperCutFailure(exc, counts) from exc


def chunk_text(paper: PaperData, chunk: Chunk) -> str:
    return (
        chunk.text
        if chunk.text is not None
        else "\n\n".join(paper.text[start:end] for start, end in chunk.ranges)
    )


def chunk_id(doc_id: str, ordinal: int, chunk: Chunk, cutter_id: str) -> str:
    """`cutter_id` = the receipt's, i.e. `CutConfig.cutter_id` of the cut."""
    override_hash = hashlib.sha256((chunk.text or "").encode("utf-8")).hexdigest()
    raw = f"{cutter_id}|{doc_id}|{ordinal}|{chunk.ranges}|{override_hash}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def preview(paper: PaperData, result: PaperCut) -> dict[str, object]:
    chunks = []
    for ordinal, chunk in enumerate(result.chunks):
        text = chunk_text(paper, chunk)
        row = {
            "ordinal": ordinal,
            "chunk_id": chunk_id(
                paper.doc_id, ordinal, chunk, result.receipt.cutter_id
            ),
            "role": chunk.role,
            "pages": list(chunk.pages),
            "heading_path": list(chunk.heading_path),
            "length": len(text),
            "flags": list(chunk.flags),
            "ranges": [list(value) for value in chunk.ranges],
            "first_200": text[:200],
        }
        if chunk.text is not None:
            row["override_text"] = chunk.text
        chunks.append(row)
    return {
        "receipt": asdict(result.receipt),
        "normalisation": result.normalisation_counts,
        "chunks": chunks,
    }
