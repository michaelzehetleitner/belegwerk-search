"""Papers, chunks, full text and quote location — everything keyed by `doc_id`."""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from pathlib import Path

from .types import Chunk, Document, Locator, _json_list

_DOCUMENT_COLUMNS = (
    "d.doc_id,d.item_key,d.title,d.authors_json,d.year,d.source_sha256,"
    "d.route,d.recipe_version,d.state,d.text_len,d.page_count,d.collections_json,"
    "d.venue,d.doi,{pages},"
    "(SELECT count(*) FROM chunks c WHERE c.doc_id=d.doc_id) "
)
_FOLD = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
    }
)


def _occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    positions: list[tuple[int, int]] = []
    offset = 0
    while (found := text.find(needle, offset)) >= 0:
        positions.append((found, found + len(needle)))
        offset = found + 1
    return positions


def _normalize(value: str) -> tuple[str, list[int], list[int]]:
    output: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\u00ad":
            if ends:
                ends[-1] = index + 1
            index += 1
            continue
        if unicodedata.combining(char):
            if ends:
                ends[-1] = index + 1
            index += 1
            continue
        if char == "-" and index and value[index - 1].isalnum():
            after = index + 1
            while after < len(value) and value[after] in " \t":
                after += 1
            newline_end = after + 2 if value[after : after + 2] == "\r\n" else after + 1
            if after < len(value) and value[after] in "\r\n":
                while newline_end < len(value) and value[newline_end] in " \t":
                    newline_end += 1
                if newline_end < len(value) and value[newline_end].isalnum():
                    index = newline_end
                    continue
        translated = char.translate(_FOLD)
        pieces = [
            part
            for part in unicodedata.normalize("NFKD", translated)
            if not unicodedata.combining(part)
        ]
        for part in pieces:
            if part.isspace():
                if output and output[-1] == " ":
                    ends[-1] = index + 1
                else:
                    output.append(" ")
                    starts.append(index)
                    ends.append(index + 1)
            else:
                output.append(part)
                starts.append(index)
                ends.append(index + 1)
        index += 1
    return "".join(output), starts, ends


class _DocumentsMixin:
    """Document, chunk, text and quote access. Mixed into `Index`; never used alone."""

    _connection: sqlite3.Connection
    _store_root: Path | None
    _flags_sql: str
    _document_sql: str

    def chunk(self, doc_id: str, chunk_id: str) -> Chunk:
        """Return one chunk; ``chunk_id`` may be a unique prefix of >= 8 hex characters."""
        prefix = len(chunk_id) < 64
        if prefix and (len(chunk_id) < 8 or set(chunk_id) - set("0123456789abcdef")):
            raise KeyError(f"chunk_id prefix needs >= 8 hex characters: {chunk_id!r}")
        rows = self._connection.execute(
            "SELECT c.doc_id,c.chunk_id,c.text,c.text_start,c.text_end,c.role,"
            "c.pages_json,c.heading_path_json,"
            f"{self._flags_sql} FROM chunks c "
            "WHERE c.doc_id=? AND c.chunk_id GLOB ? LIMIT 2",
            (doc_id, chunk_id + "*" if prefix else chunk_id),
        ).fetchall()
        if len(rows) != 1:
            raise KeyError((doc_id, chunk_id, "ambiguous" if rows else "missing"))
        row = rows[0]
        return Chunk(
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
            list(_json_list(row[6])),
            list(_json_list(row[7])),
            list(_json_list(row[8])),
        )

    def document(self, doc_id: str) -> Document:
        row = self._connection.execute(
            f"SELECT {self._document_sql}FROM documents d WHERE d.doc_id=?",
            (doc_id,),
        ).fetchone()
        if row is None:
            raise KeyError(doc_id)
        return self._document(row)

    def _document(self, row: sqlite3.Row) -> Document:
        return Document(
            doc_id=row[0],
            item_key=row[1],
            title=row[2],
            authors=list(_json_list(row[3])),
            year=row[4],
            source_pdf_sha256=row[5],
            route=row[6],
            recipe_version=row[7],
            state=row[8],
            text_len=row[9],
            page_count=row[10],
            source_pdf=self._source_pdf(row[0]),
            collections=list(_json_list(row[11])),
            venue=row[12],
            doi=row[13],
            pages=row[14],
            chunk_count=row[15],
        )

    def papers(
        self,
        *,
        author: str | None = None,
        title: str | None = None,
        year: int | tuple[int, int] | None = None,
        collection: str | None = None,
        doc_ids: list[str] | None = None,
        limit: int = 50,
    ) -> list[Document]:
        if not any(
            value is not None for value in (author, title, year, collection, doc_ids)
        ):
            raise ValueError("papers() requires at least one filter")
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if doc_ids == []:
            return []
        clauses: list[str] = []
        values: list[object] = []
        if author is not None:
            creator_name = (
                "CASE WHEN creator.type='object' THEN trim("
                "COALESCE(json_extract(creator.value,'$.lastName'),'')||' '||"
                "COALESCE(json_extract(creator.value,'$.firstName'),'')) "
                "ELSE CAST(creator.value AS TEXT) END"
            )
            creator_name_reversed = (
                "CASE WHEN creator.type='object' THEN trim("
                "COALESCE(json_extract(creator.value,'$.firstName'),'')||' '||"
                "COALESCE(json_extract(creator.value,'$.lastName'),'')) "
                "ELSE CAST(creator.value AS TEXT) END"
            )
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(COALESCE(d.authors_json,'[]')) creator "
                f"WHERE instr(unicode_casefold({creator_name}),unicode_casefold(?))>0 "
                f"OR instr(unicode_casefold({creator_name_reversed}),"
                "unicode_casefold(?))>0)"
            )
            values.extend((author, author))
        if title is not None:
            clauses.append(
                "instr(unicode_casefold(COALESCE(d.title,'')),unicode_casefold(?))>0"
            )
            values.append(title)
        if isinstance(year, tuple):
            if len(year) != 2 or year[0] > year[1]:
                raise ValueError("year range must be an inclusive (start, end) pair")
            clauses.append("d.year BETWEEN ? AND ?")
            values.extend(year)
        elif year is not None:
            clauses.append("d.year=?")
            values.append(year)
        if collection is not None:
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(COALESCE(d.collections_json,'[]')) c "
                "WHERE instr(unicode_casefold(CAST(c.value AS TEXT)),"
                "unicode_casefold(?))>0)"
            )
            values.append(collection)
        if doc_ids is not None:
            clauses.append(f"d.doc_id IN ({','.join('?' for _ in doc_ids)})")
            values.extend(doc_ids)
        rows = self._connection.execute(
            f"SELECT {self._document_sql}"
            f"FROM documents d WHERE {' AND '.join(clauses)} "
            "ORDER BY unicode_casefold(COALESCE(d.title,d.doc_id)),d.doc_id LIMIT ?",
            [*values, limit],
        ).fetchall()
        return [self._document(row) for row in rows]

    def collections(self) -> list[tuple[str, int]]:
        return [
            (str(row[0]), int(row[1]))
            for row in self._connection.execute(
                "SELECT CAST(c.value AS TEXT),count(DISTINCT d.doc_id) "
                "FROM documents d,json_each(COALESCE(d.collections_json,'[]')) c "
                "GROUP BY CAST(c.value AS TEXT) "
                "ORDER BY unicode_casefold(CAST(c.value AS TEXT)),c.value"
            )
        ]

    def _full_text(self, doc_id: str) -> str:
        row = self._connection.execute(
            "SELECT text FROM documents WHERE doc_id=?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(doc_id)
        return row[0].decode("utf-8") if isinstance(row[0], bytes) else str(row[0])

    def _source_pdf(self, doc_id: str) -> Path | None:
        if self._store_root is None:
            return None
        path = self._store_root / "documents" / doc_id / "source.pdf"
        return path if path.is_file() else None

    def text(self, doc_id: str, start: int, end: int) -> str:
        if start < 0 or end < start:
            raise ValueError("text range must satisfy 0 <= start <= end")
        return self._full_text(doc_id)[start:end]

    def find_quote(self, doc_id: str, quote: str) -> list[Locator]:
        if not quote:
            return []
        text = self._full_text(doc_id)
        exact = _occurrences(text, quote)
        if exact:
            return [
                Locator(start, end, self._pages(doc_id, start, end), True)
                for start, end in exact
            ]
        normalized, starts, ends = _normalize(text)
        needle, _, _ = _normalize(quote)
        needle = needle.strip()
        if not needle:
            return []
        found = _occurrences(normalized, needle)
        return [
            Locator(
                starts[start],
                ends[end - 1],
                self._pages(doc_id, starts[start], ends[end - 1]),
                False,
            )
            for start, end in found
        ]

    def _pages(self, doc_id: str, start: int, end: int) -> list[int]:
        rows = self._connection.execute(
            "SELECT pages_json FROM page_ranges WHERE doc_id=? AND text_end>? AND text_start<?",
            (doc_id, start, end),
        ).fetchall()
        pages = {page for row in rows for page in _json_list(row[0])}
        if not pages:
            rows = self._connection.execute(
                "SELECT pages_json FROM chunks WHERE doc_id=? AND text_end>? AND text_start<?",
                (doc_id, start, end),
            ).fetchall()
            pages = {page for row in rows for page in _json_list(row[0])}
        return sorted(pages)

    def bibliography(self, doc_id: str) -> list[dict]:
        if (
            self._connection.execute(
                "SELECT 1 FROM documents WHERE doc_id=?", (doc_id,)
            ).fetchone()
            is None
        ):
            raise KeyError(doc_id)
        rows = self._connection.execute(
            "SELECT entry_id,source,text_start,text_end,authors_json,year,title,venue,doi,"
            "raw_text,fields_json FROM bibliography WHERE doc_id=? ORDER BY entry_id",
            (doc_id,),
        )
        return [
            {
                "entry_id": row[0],
                "source": row[1],
                "text_start": row[2],
                "text_end": row[3],
                "authors": _json_list(row[4]),
                "year": row[5],
                "title": row[6],
                "venue": row[7],
                "doi": row[8],
                "raw_text": row[9],
                "fields": json.loads(row[10]) if row[10] else {},
            }
            for row in rows
        ]
