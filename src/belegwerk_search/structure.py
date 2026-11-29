"""What the paper is made of: sections, tables and the printed-page series.

All three are read on demand from the Contract-A store or from the chunk rows —
no index column exists for any of them.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import OrderedDict
from pathlib import Path

from .pagination import Pagination, fit_pagination, parse_range, read_furniture
from .types import Cell, Section, Table, TableInfo, _json_list

_FURNITURE_CACHE_SIZE = 32
_TABLE_STATEMENT_RE = re.compile(
    r"^Table .*?\. Row: (.*?)\. Column: (.*?)\. Value: (.*)\.$", re.DOTALL
)


def _string_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _int_value(value: object, default: int) -> int:
    return int(value) if isinstance(value, int) else default


def _bbox(value: object) -> list[float]:
    if not isinstance(value, list) or len(value) != 4:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(part) for part in value]


def _table_statements(payload: dict[str, object]) -> list[dict[str, object]]:
    statements = payload.get("statements")
    if not isinstance(statements, list):
        return []
    return [statement for statement in statements if isinstance(statement, dict)]


def _parsed_statement(
    statement: dict[str, object],
) -> tuple[str, str, str, list[float], int] | None:
    text = statement.get("text")
    bbox = _bbox(statement.get("cell_bbox"))
    page_index = _int_value(statement.get("page_index"), 0)
    if not isinstance(text, str) or bbox == [0.0, 0.0, 0.0, 0.0]:
        return None
    match = _TABLE_STATEMENT_RE.match(text)
    if match is None:
        return None
    return match.group(1), match.group(2), match.group(3), bbox, page_index


def _clusters(values: list[float], sizes: list[float]) -> list[int]:
    groups: list[float] = []
    result = [0] * len(values)
    for original, (value, size) in sorted(
        enumerate(zip(values, sizes)), key=lambda item: item[1][0]
    ):
        tolerance = max(1.0, size / 2.0)
        for group_index, center in enumerate(groups):
            if abs(value - center) <= tolerance:
                groups[group_index] = (center + value) / 2.0
                result[original] = group_index
                break
        else:
            result[original] = len(groups)
            groups.append(value)
    return result


def _table_cells(
    statements: list[dict[str, object]],
) -> tuple[list[Cell], list[str], list[str], int, int]:
    parsed = [
        item for statement in statements if (item := _parsed_statement(statement))
    ]
    if not parsed:
        return [], [], [], 0, 0
    row_indices = _clusters(
        [((item[3][1] + item[3][3]) / 2) for item in parsed],
        [item[3][3] - item[3][1] for item in parsed],
    )
    column_indices = _clusters(
        [((item[3][0] + item[3][2]) / 2) for item in parsed],
        [item[3][2] - item[3][0] for item in parsed],
    )
    row_headers = [""] * (max(row_indices) + 1)
    column_headers = [""] * (max(column_indices) + 1)
    cells = []
    for item, row, column in zip(parsed, row_indices, column_indices):
        row_header, column_header, value, bbox, page_index = item
        row_headers[row] = row_header
        column_headers[column] = column_header
        cells.append(
            Cell(row, column, row_header, column_header, value, bbox, page_index)
        )
    return cells, row_headers, column_headers, len(row_headers), len(column_headers)


def _header_quality(
    payload: dict[str, object], statements: list[dict[str, object]]
) -> str:
    parsed = [
        item for statement in statements if (item := _parsed_statement(statement))
    ]
    if parsed and sum(not item[1].strip() for item in parsed) > len(parsed) * 0.2:
        return "missing"
    column_source = payload.get("column_header_source")
    row_source = payload.get("row_header_source")
    if column_source == "marked" and row_source == "marked":
        return "marked"
    return "inferred"


class _StructureMixin:
    """Sections, tables and pagination. Mixed into `Index`; never used alone."""

    _connection: sqlite3.Connection
    _store_root: Path | None
    _pages_sql: str
    _furniture_cache: OrderedDict[str, tuple[int, tuple]]

    def tables(self, doc_id: str) -> list[TableInfo]:
        return [
            self._table_info(index, payload)
            for index, payload in enumerate(self._table_payloads(doc_id))
        ]

    def table(self, doc_id: str, index: int) -> Table:
        payloads = self._table_payloads(doc_id)
        if index < 0:
            raise IndexError(index)
        try:
            payload = payloads[index]
        except IndexError:
            raise IndexError(index) from None
        statements = _table_statements(payload)
        cells, row_headers, column_headers, rows, columns = _table_cells(statements)
        info = self._table_info(
            index, payload, rows=rows, columns=columns, cells=len(cells)
        )
        return Table(
            index=info.index,
            label=info.label,
            caption=info.caption,
            page_index=info.page_index,
            page_label=info.page_label,
            bbox=info.bbox,
            rows=info.rows,
            columns=info.columns,
            header_quality=info.header_quality,
            row_headers=row_headers,
            column_headers=column_headers,
            cells=cells,
        )

    def pagination(self, doc_id: str) -> Pagination:
        """The printed-page series of one document, high-confidence band only.

        Read on demand from the Contract-A store's ``furniture_role`` rows; no index
        change. When the document carries a Zotero page range and the fitted folios
        fall outside it, the folio is the publication's own self-pagination and the
        printed page is computed from the range instead (``source="series"``).
        """

        row = self._connection.execute(
            f"SELECT {self._pages_sql} FROM documents WHERE doc_id=?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(doc_id)
        furniture_pages, reads = self._furniture(doc_id)
        return fit_pagination(doc_id, furniture_pages, reads, parse_range(row[0]))

    def _furniture(self, doc_id: str) -> tuple[int, tuple]:
        cached = self._furniture_cache.pop(doc_id, None)
        if cached is not None:
            self._furniture_cache[doc_id] = cached
            return cached
        with sqlite3.connect(
            f"file:{self._paper_sqlite(doc_id)}?mode=ro", uri=True
        ) as connection:
            cached = read_furniture(connection)
        self._furniture_cache[doc_id] = cached
        if len(self._furniture_cache) > _FURNITURE_CACHE_SIZE:
            self._furniture_cache.popitem(last=False)
        return cached

    def _paper_sqlite(self, doc_id: str) -> Path:
        if self._store_root is None:
            raise FileNotFoundError("index profile has no Contract-A store_root")
        if not doc_id.startswith("zot_") or "/" in doc_id or "\\" in doc_id:
            raise KeyError(doc_id)
        database = self._store_root / "documents" / doc_id / "paper.sqlite"
        if database.is_symlink() or not database.is_file():
            raise KeyError(doc_id)
        return database.resolve()

    def _table_payloads(self, doc_id: str) -> list[dict[str, object]]:
        with sqlite3.connect(
            f"file:{self._paper_sqlite(doc_id)}?mode=ro", uri=True
        ) as connection:
            rows = connection.execute(
                "SELECT payload FROM structure WHERE kind='table_serialisation' ORDER BY ordinal"
            )
            payloads: list[dict[str, object]] = []
            for row in rows:
                try:
                    payload = json.loads(row[0])
                except (TypeError, json.JSONDecodeError) as exc:
                    raise RuntimeError("invalid table_serialisation payload") from exc
                if not isinstance(payload, dict):
                    raise TypeError("table_serialisation payload is not an object")
                payloads.append(payload)
            return payloads

    def _table_info(
        self,
        index: int,
        payload: dict[str, object],
        *,
        rows: int | None = None,
        columns: int | None = None,
        cells: int | None = None,
    ) -> TableInfo:
        statements = _table_statements(payload)
        derived_cells_list, _, _, derived_rows, derived_columns = _table_cells(
            statements
        )
        derived_cells = len(derived_cells_list)
        page_index = _int_value(payload.get("page_index"), 0)
        bbox = _bbox(payload.get("table_bbox"))
        return TableInfo(
            index,
            _string_or_none(payload.get("label")),
            _string_or_none(payload.get("caption")),
            page_index,
            str(page_index + 1),
            bbox,
            derived_rows if rows is None else rows,
            derived_columns if columns is None else columns,
            derived_cells if cells is None else cells,
            _header_quality(payload, statements),
        )

    def sections(self, doc_id: str) -> list[Section]:
        if (
            self._connection.execute(
                "SELECT 1 FROM documents WHERE doc_id=?", (doc_id,)
            ).fetchone()
            is None
        ):
            raise KeyError(doc_id)
        rows = self._connection.execute(
            "SELECT ordinal,text_start,text_end,role,heading_path_json,pages_json "
            "FROM chunks WHERE doc_id=? ORDER BY ordinal",
            (doc_id,),
        )

        sections: list[dict[str, object]] = []
        references: dict[str, object] | None = None
        for row in rows:
            _, text_start, text_end, role, heading_json, pages_json = row
            pages = set(_json_list(pages_json))
            if role == "bibliography":
                if references is None:
                    references = {
                        "heading_path": ["References"],
                        "text_start": text_start,
                        "text_end": text_end,
                        "pages": pages,
                        "chunk_count": 1,
                    }
                else:
                    references["text_end"] = text_end
                    references["pages"].update(pages)
                    references["chunk_count"] += 1
                continue

            heading_path = _json_list(heading_json)
            if not heading_path and sections:
                heading_path = sections[-1]["heading_path"]
            if sections and sections[-1]["heading_path"] == heading_path:
                section = sections[-1]
                section["text_end"] = text_end
                section["pages"].update(pages)
                section["chunk_count"] += 1
                continue
            sections.append(
                {
                    "heading_path": heading_path,
                    "text_start": text_start,
                    "text_end": text_end,
                    "pages": pages,
                    "chunk_count": 1,
                }
            )

        if references is not None:
            sections.append(references)
        return [
            Section(
                index,
                list(section["heading_path"]),
                section["text_start"],
                section["text_end"],
                sorted(section["pages"]),
                section["chunk_count"],
            )
            for index, section in enumerate(sections)
        ]
