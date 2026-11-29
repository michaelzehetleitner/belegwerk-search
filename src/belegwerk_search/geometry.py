"""Where a text range sits on the page, and the page picture that proves it."""

from __future__ import annotations

import hashlib
import sqlite3
import struct
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .types import Geometry, PageGeometry, Rendering, _TokenData

_TOKEN_CACHE_SIZE = 8


class _GeometryMixin:
    """`locate` and `render`. Mixed into `Index`; never used alone."""

    _connection: sqlite3.Connection
    _store_root: Path | None
    _token_cache: OrderedDict[str, _TokenData]

    def locate(self, doc_id: str, start: int, end: int) -> Geometry:
        if start < 0 or end < start:
            raise ValueError("text range must satisfy 0 <= start <= end")
        row = self._connection.execute(
            "SELECT page_count FROM documents WHERE doc_id=?", (doc_id,)
        ).fetchone()
        if row is None:
            raise KeyError(doc_id)
        token_data = self._token_data(doc_id)
        grouped: dict[int, list[list[float]]] = {}
        for page, x0, y0, x1, y1, offset, length in token_data.words:
            if offset < end and offset + length > start:
                grouped.setdefault(page, []).append([x0, y0, x1, y1])
        pages: list[PageGeometry] = []
        for page, rects in sorted(grouped.items()):
            try:
                width, height = token_data.page_sizes[page]
            except KeyError as exc:
                raise RuntimeError(f"token page {page} has no page_frame") from exc
            pages.append(
                PageGeometry(
                    page,
                    str(page + 1),
                    width,
                    height,
                    rects,
                    [
                        min(rect[0] for rect in rects),
                        min(rect[1] for rect in rects),
                        max(rect[2] for rect in rects),
                        max(rect[3] for rect in rects),
                    ],
                )
            )
        return Geometry(doc_id, token_data.pdf_sha256, int(row[0]), pages)

    def render(
        self,
        doc_id: str,
        page_index: int,
        rects: list[list[float]] | None = None,
        *,
        dpi: int = 150,
        crop: str = "region",
        margin_pt: float = 36.0,
    ) -> Rendering:
        """Render one source page with optional token-box highlights."""
        if dpi <= 0:
            raise ValueError("dpi must be positive")
        if crop not in {"region", "page"}:
            raise ValueError("crop must be 'region' or 'page'")
        if margin_pt < 0:
            raise ValueError("margin_pt must be non-negative")
        token_data = self._token_data(doc_id)
        source_pdf = self._source_pdf(doc_id)
        if source_pdf is None:
            raise FileNotFoundError(f"source PDF is unavailable for {doc_id!r}")
        try:
            import pymupdf
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise RuntimeError(
                "render() requires the pymupdf runtime dependency"
            ) from exc

        supplied_rects = (
            [] if rects is None else [self._render_rect(rect) for rect in rects]
        )
        with pymupdf.open(source_pdf) as pdf:
            if page_index < 0 or page_index >= pdf.page_count:
                raise IndexError(page_index)
            page = pdf[page_index]
            page_rect = page.rect
            if crop == "page" or not supplied_rects:
                clip_rect = page_rect
            else:
                page_words = [
                    word for word in token_data.words if word[0] == page_index
                ]
                if page_words:
                    column_left = min(word[1] for word in page_words)
                    column_right = max(word[3] for word in page_words)
                else:
                    column_left, column_right = page_rect.x0, page_rect.x1
                vertical_margin = max(margin_pt, 3 * 12.0)
                union_top = min(rect[1] for rect in supplied_rects)
                union_bottom = max(rect[3] for rect in supplied_rects)
                clip_rect = pymupdf.Rect(
                    max(page_rect.x0, column_left - margin_pt),
                    max(page_rect.y0, union_top - vertical_margin),
                    min(page_rect.x1, column_right + margin_pt),
                    min(page_rect.y1, union_bottom + vertical_margin),
                )
                if clip_rect.x0 >= clip_rect.x1 or clip_rect.y0 >= clip_rect.y1:
                    clip_rect = page_rect
            for rect in supplied_rects:
                padded = pymupdf.Rect(rect)
                padded.x0 -= 1.0
                padded.y0 -= 1.0
                padded.x1 += 1.0
                padded.y1 += 1.0
                page.draw_rect(
                    padded,
                    color=None,
                    fill=(1.0, 1.0, 0.0),
                    fill_opacity=0.35,
                    width=0,
                )
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(dpi / 72.0, dpi / 72.0),
                clip=clip_rect,
                alpha=False,
            )
            return Rendering(
                pixmap.tobytes("png"),
                page_index,
                str(page_index + 1),
                pixmap.width,
                pixmap.height,
                [float(value) for value in clip_rect],
                token_data.pdf_sha256,
            )

    @staticmethod
    def _render_rect(rect: list[float]) -> list[float]:
        if len(rect) != 4:
            raise ValueError("render rects must contain four coordinates")
        values = [float(value) for value in rect]
        if not all(np.isfinite(value) for value in values):
            raise ValueError("render rects must contain finite coordinates")
        if values[0] > values[2] or values[1] > values[3]:
            raise ValueError("render rect coordinates must be ordered")
        return values

    def _token_data(self, doc_id: str) -> _TokenData:
        cached = self._token_cache.pop(doc_id, None)
        if cached is not None:
            self._token_cache[doc_id] = cached
            return cached
        if self._store_root is None:
            raise FileNotFoundError("index profile has no Contract-A store_root")
        paper_dir = self._store_root / "documents" / doc_id
        source_pdf = paper_dir / "source.pdf"
        digest = hashlib.sha256()
        with source_pdf.open("rb") as source:
            while block := source.read(1024 * 1024):
                digest.update(block)
        database = (paper_dir / "paper.sqlite").resolve()
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only=ON")
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tokens'"
            ).fetchone()
            words: tuple[tuple[int, float, float, float, float, int, int], ...] = ()
            sizes: dict[int, tuple[float, float]] = {}
            if exists is not None:
                rows = connection.execute(
                    "SELECT encoding,token_count,packed FROM tokens"
                ).fetchmany(2)
                if len(rows) != 1 or rows[0]["encoding"] != "bwt1-le-f64-u32":
                    raise RuntimeError("tokens must contain one bwt1-le-f64-u32 row")
                packed = rows[0]["packed"]
                if not isinstance(packed, bytes) or len(packed) < 8:
                    raise RuntimeError("tokens packed payload is truncated")
                magic, count = struct.unpack_from("<4sI", packed)
                record_size = struct.calcsize("<I4dII")
                if (
                    magic != b"BWT1"
                    or count != rows[0]["token_count"]
                    or len(packed) != 8 + count * record_size
                ):
                    raise RuntimeError("tokens packed payload header/count mismatch")
                words = tuple(
                    struct.unpack_from("<I4dII", packed, 8 + index * record_size)
                    for index in range(count)
                )
                for frame in connection.execute(
                    "SELECT page_index,parsed_rotate,source_crop_box,parsed_crop_box,"
                    "source_media_box,parsed_media_box FROM structure "
                    "WHERE kind='page_frame'"
                ):
                    box = frame["parsed_crop_box"] or frame["source_crop_box"]
                    box = box or frame["parsed_media_box"] or frame["source_media_box"]
                    if frame["page_index"] is None or not isinstance(box, bytes):
                        raise RuntimeError("page_frame has invalid parsed geometry")
                    x0, y0, x1, y1 = struct.unpack("<4d", box)
                    width, height = x1 - x0, y1 - y0
                    if int(frame["parsed_rotate"] or 0) % 180:
                        width, height = height, width
                    sizes[int(frame["page_index"])] = (width, height)
        data = _TokenData(digest.hexdigest(), words, sizes)
        self._token_cache[doc_id] = data
        if len(self._token_cache) > _TOKEN_CACHE_SIZE:
            self._token_cache.popitem(last=False)
        return data
