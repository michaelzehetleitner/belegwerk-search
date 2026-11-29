"""Recover the printed folio of a page from the store's furniture rows.

Contract B §B.7 V5. The folio lives in the ``furniture_role`` structure rows docling
strips out of ``text`` (running heads and feet); the page it sits on is
``payload.item.prov[0].page_no`` (1-based) — the ``page_index`` column of those rows is
NULL and must not be used. Numbers read from the furniture vote on a linear fit
``printed = a * page_index + b``; a constant (a year, a volume, an "of N" total, a
publisher code) can never win a vote on a value that must increment.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field

_WHOLE, _EDGE, _INTERIOR = 2.0, 1.0, 0.25
_MAX_ROW_CHARS = 400
_MAX_NUMBERS = 12
_MAX_VALUE = 99_999
_MAX_WORK_START = 4
_ARABIC_RE = re.compile(r"^\d{1,5}$")
_DIGITS_RE = re.compile(r"\d{1,5}")
_PREFIX_RE = re.compile(r"^([A-Za-z]{1,2})[‐-―\-]?(\d{1,5})$")
_ROMAN_RE = re.compile(
    r"^(?=[MDCLXVI]{1,15}$)M{0,4}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})$"
)
_ROMAN_VALUES = (
    ("M", 1000),
    ("CM", 900),
    ("D", 500),
    ("CD", 400),
    ("C", 100),
    ("XC", 90),
    ("L", 50),
    ("XL", 40),
    ("X", 10),
    ("IX", 9),
    ("V", 5),
    ("IV", 4),
    ("I", 1),
)
_STRIP = "()[]{}<>.,;:!?\"'“”‘’`·|/\\-–—−*#§ \t"
_RANGE_RE = re.compile(r"^\s*(\d{1,5})\s*(?:[-–—−]\s*(\d{1,5})\s*)?$")


@dataclass(frozen=True, slots=True)
class PrintedPage:
    """One page whose printed number was read from that page's own furniture."""

    page_index: int
    printed_page: str
    source: str
    basis: str


@dataclass(frozen=True, slots=True)
class Pagination:
    """The fitted printed-page series of one document and its high-confidence band.

    ``fit`` is ``(a, b)`` for ``printed = a * page_index + b``; ``(0, 0)`` with
    ``support == 0`` means no number was recoverable at all. ``pages`` holds the high
    band only: an absent entry means "no recoverable printed number", never a guess.
    """

    doc_id: str
    fit: tuple[int, int]
    support: int
    kind: str
    prefix: str | None
    pages: dict[int, PrintedPage] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _Read:
    page_index: int
    value: int
    kind: str
    prefix: str | None
    weight: float
    literal: str


def _roman_value(token: str) -> int | None:
    upper = token.upper()
    if token not in (upper, token.lower()) or not _ROMAN_RE.match(upper):
        return None
    total, offset = 0, 0
    for symbol, value in _ROMAN_VALUES:
        while upper.startswith(symbol, offset):
            total += value
            offset += len(symbol)
    return total or None


def _to_roman(value: int) -> str:
    out = []
    for symbol, amount in _ROMAN_VALUES:
        while value >= amount:
            out.append(symbol)
            value -= amount
    return "".join(out).lower()


def _reads(page_index: int, text: str) -> list[_Read]:
    """Numeric readings of one furniture row, weighted by how the number sits in it."""

    stripped = text.strip()
    if not stripped or len(stripped) > _MAX_ROW_CHARS:
        return []
    tokens = stripped.split()
    reads: list[_Read] = []
    for position, token in enumerate(tokens):
        core = token.strip(_STRIP)
        if not core:
            continue
        if len(tokens) == 1:
            weight = _WHOLE
        elif position in (0, len(tokens) - 1):
            weight = _EDGE
        else:
            weight = _INTERIOR
        if _ARABIC_RE.match(core):
            reads.append(_Read(page_index, int(core), "arabic", None, weight, core))
            continue
        if weight > _INTERIOR:
            roman = _roman_value(core)
            if roman is not None:
                reads.append(_Read(page_index, roman, "roman", None, weight, core))
                continue
            prefixed = _PREFIX_RE.match(core)
            if prefixed is not None:
                value, prefix = int(prefixed.group(2)), prefixed.group(1).upper()
                reads.append(_Read(page_index, value, "prefixed", prefix, weight, core))
                continue
        reads.extend(
            _Read(page_index, int(digits), "arabic", None, _INTERIOR, digits)
            for digits in _DIGITS_RE.findall(core)[:_MAX_NUMBERS]
        )
    return reads


def read_furniture(connection: sqlite3.Connection) -> tuple[int, tuple[_Read, ...]]:
    """Parse every ``furniture_role`` row of one paper into weighted numeric readings.

    Returns the number of pages carrying furniture (the denominator of the support
    threshold) and the readings themselves.
    """

    pages: set[int] = set()
    reads: list[_Read] = []
    for row in connection.execute(
        "SELECT payload FROM structure WHERE kind='furniture_role' ORDER BY ordinal"
    ):
        try:
            payload = json.loads(row[0])
        except (TypeError, ValueError):
            continue
        item = payload.get("item") if isinstance(payload, dict) else None
        if not isinstance(item, dict):
            continue
        provenance, text = item.get("prov"), item.get("text")
        if not isinstance(provenance, list) or not provenance:
            continue
        first = provenance[0]
        page_no = first.get("page_no") if isinstance(first, dict) else None
        if not isinstance(page_no, int) or page_no < 1:
            continue
        pages.add(page_no - 1)
        if isinstance(text, str):
            reads.extend(_reads(page_no - 1, text))
    return len(pages), tuple(reads)


def parse_range(pages: str | None) -> tuple[int, int] | None:
    """Parse a Zotero page range ("1425-1449", "1425-49", "289") into (start, end).

    Bounded by the same five digits a folio may have: Frontiers and Elsevier record
    an article number ("703280", "102370") in the same field, and a six-digit page
    is not a page.
    """

    match = _RANGE_RE.match(pages or "")
    if match is None:
        return None
    start = int(match.group(1))
    if match.group(2) is None:
        return start, start
    end, tail = int(match.group(2)), match.group(2)
    if end < start and len(tail) < len(match.group(1)):
        end = int(match.group(1)[: len(match.group(1)) - len(tail)] + tail)
    return (start, end) if end >= start else (start, start)


def _votes(reads: tuple[_Read, ...]) -> dict[tuple, dict[tuple[int, int], float]]:
    """Best weight per (page, value) for every (a, b, kind, prefix) hypothesis.

    A value is counted once per page however often it is printed there, but a two-up
    page that shows both of its folios backs its own ``b`` twice — which is what
    separates ``b`` from ``b - 1`` when one image carries two printed pages.
    """

    votes: dict[tuple, dict[tuple[int, int], float]] = {}
    for read in reads:
        if not 1 <= read.value <= _MAX_VALUE:
            continue
        for a, scale, offsets in ((1, 1.0, (0,)), (2, 0.5, (0, 1))):
            for offset in offsets:
                b = read.value - a * read.page_index - offset
                if a * read.page_index + b < 1:
                    continue
                by_read = votes.setdefault((a, b, read.kind, read.prefix), {})
                seen, weight = (read.page_index, read.value), read.weight * scale
                if by_read.get(seen, 0.0) < weight:
                    by_read[seen] = weight
    return votes


def _best(
    votes: dict[tuple, dict[tuple[int, int], float]], min_support: int
) -> tuple | None:
    """The winning hypothesis.

    Passing the support threshold comes first, then the number of pages backing the
    hypothesis, then the summed weight. Pages before weight, because a book's index
    can print its folio alone in the header (whole-row, heaviest) while the body
    prints it beside a running title (edge) — the body is the longer sequence and the
    one the reader means. Weight decides between sequences of the same length, which
    is where a court stamp ("Page 15 of 32", interior) meets a journal folio (edge).
    """

    best: tuple | None = None
    for key, by_read in votes.items():
        support = len({page_index for page_index, _ in by_read})
        rank = (
            support >= min_support,
            support,
            round(sum(by_read.values()), 6),
            -key[0],
            -abs(key[1]),
            key[1],
            key[2],
            key[3] or "",
        )
        if best is None or rank > best[0]:
            best = (rank, key, support)
    return best


def _render(value: int, kind: str, prefix: str | None) -> str:
    if kind == "roman":
        return _to_roman(value)
    return f"{prefix}{value}" if kind == "prefixed" else str(value)


def fit_pagination(
    doc_id: str,
    furniture_pages: int,
    reads: tuple[_Read, ...],
    page_range: tuple[int, int] | None,
) -> Pagination:
    """Vote on a pagination fit and retain only high-confidence labels.

    Substitute the publication's page range only when the fitted numbering starts
    at page 1 and the fitted span does not overlap that range. Checking both
    conditions avoids replacing genuine printed folios with metadata numbering."""

    min_support = max(3, -(-furniture_pages // 5))
    best = _best(_votes(reads), min_support)
    if best is None:
        return Pagination(doc_id, (0, 0), 0, "arabic", None)
    (a, b, kind, prefix), support = best[1], best[2]
    if support < min_support:
        return Pagination(doc_id, (a, b), support, kind, prefix)
    literals: dict[int, str] = {}
    for read in reads:
        if read.kind != kind or read.prefix != prefix:
            continue
        predicted = a * read.page_index + b
        if read.value == predicted or (a == 2 and read.value == predicted + 1):
            literals.setdefault(read.page_index, read.literal)
    work_start = (1 - b) // a if (1 - b) % a == 0 else -1
    series_start = None
    if (
        page_range is not None
        and kind != "roman"
        and literals
        and 0 <= work_start <= _MAX_WORK_START
    ):
        last = max(read.page_index for read in reads)
        low, high = max(1, b), a * last + b + a - 1
        if high < page_range[0] or low > page_range[1]:
            series_start = page_range[0]
    printed_pages: dict[int, PrintedPage] = {}
    for page_index, literal in sorted(literals.items()):
        if series_start is not None:
            left = series_start + a * (page_index - work_start)
            printed = f"{left}-{left + 1}" if a == 2 else str(left)
        elif a == 2:
            left = a * page_index + b
            printed = f"{_render(left, kind, prefix)}-{_render(left + 1, kind, prefix)}"
        else:
            printed = literal
        printed_pages[page_index] = PrintedPage(
            page_index, printed, "folio" if series_start is None else "series", "read"
        )
    return Pagination(doc_id, (a, b), support, kind, prefix, printed_pages)
