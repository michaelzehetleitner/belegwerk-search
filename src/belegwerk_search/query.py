"""Lexical query construction: user text into FTS5 atoms, and the filter clause."""

from __future__ import annotations

import re
import unicodedata

from .types import LexicalQuery

_MIN_PREFIX_CHARS = 3
_TOKEN_RE = re.compile(r"([^\W_]+)(\*?)(?![^\W_])")
_FRAGMENT_RE = re.compile(r'"([^"\x00]*)"(\*?)|([^\s"\x00]+)')
_BIBLIOGRAPHY_HEADINGS = (
    "references",
    "bibliography",
    "reference list",
    "literaturverzeichnis",
    "literatur",
    "quellenverzeichnis",
)
_SECTION_SYNONYMS = {
    "method": ("method", "methods", "materials and methods", "methode", "methoden"),
    "methods": ("method", "methods", "materials and methods", "methode", "methoden"),
    "materials and methods": (
        "method",
        "methods",
        "materials and methods",
        "methode",
        "methoden",
    ),
    "methode": ("method", "methods", "materials and methods", "methode", "methoden"),
    "methoden": ("method", "methods", "materials and methods", "methode", "methoden"),
    "introduction": ("introduction", "einleitung"),
    "einleitung": ("introduction", "einleitung"),
}


def _unicode_casefold(value: object) -> str:
    return lexical_fold(value).casefold()


def lexical_fold(value: object) -> str:
    """The word index's one sameness rule: Unicode compatibility equivalence (NFKC).

    Index text and query words pass through it, so a ligature (U+FB01), a math-italic
    letter or a superscript digit matches the plain letters a reader types."""
    return unicodedata.normalize("NFKC", str(value or ""))


def _safe_match(text: str, *, all_terms: bool = False) -> str | None:
    """Turn arbitrary user input into quoted FTS atoms with no exposed syntax."""
    return _match_expression(_query_parts(text), all_terms=all_terms)


def _tokens(text: str) -> tuple[str, ...]:
    """Words of a fragment; a `*` ending a word is kept, one inside it is dropped."""
    return tuple(
        word + star
        for word, star in _TOKEN_RE.findall(lexical_fold(text).replace("_", " "))
    )


def _literal(word: str) -> str:
    return word.removesuffix("*")


def _applied(word: str) -> str:
    """Keep a trailing `*` only when the stem is long enough to be a useful prefix."""
    stem = _literal(word)
    return f"{stem}*" if word != stem and len(stem) >= _MIN_PREFIX_CHARS else stem


def _query_parts(text: str) -> list[tuple[str, ...]]:
    parts: list[tuple[str, ...]] = []
    for match in _FRAGMENT_RE.finditer(text):
        phrase, star, bare = match.groups()
        if phrase is None:
            # One whitespace-delimited fragment is one concept, even when a hyphen or
            # apostrophe splits it into several FTS tokens. Extending `parts` here made
            # "Ich-Stärke" two independent OR atoms, so the query matched every chunk
            # containing "Ich" and the ten it returned held no compound at all — a
            # search that hides both presence and absence. As a phrase the same index
            # answers with the matching occurrences.
            if words := _tokens(bare or ""):
                parts.append(
                    tuple(_literal(word) for word in words[:-1])
                    + (_applied(words[-1]),)
                )
        elif words := _tokens(phrase):
            last = words[-1] if words[-1].endswith("*") else words[-1] + star
            parts.append(
                tuple(_literal(word) for word in words[:-1]) + (_applied(last),)
            )
    return list(dict.fromkeys(parts))


def _atom(part: tuple[str, ...]) -> str:
    """One FTS5 atom — a quoted phrase, prefix `*` outside the quotes (`"achiev"*`)."""
    quoted = '"{}"'.format(" ".join(_literal(word) for word in part))
    return f"{quoted}*" if part[-1].endswith("*") else quoted


def _match_expression(
    parts: list[tuple[str, ...]], *, all_terms: bool = False
) -> str | None:
    operator = " AND " if all_terms else " OR "
    return operator.join(_atom(part) for part in parts if part) or None


def lexical_query(text: str, *, all_terms: bool = False) -> LexicalQuery:
    """How a lexical query reads: applied terms (prefix ones keep `*`) and the MATCH."""
    parts = _query_parts(text)
    return LexicalQuery(
        tuple(part[0] if len(part) == 1 else _atom(part) for part in parts),
        _match_expression(parts, all_terms=all_terms),
    )


def _filters(
    doc_ids: list[str] | None,
    item_keys: list[str] | None,
    collection: str | None,
    section: str | None,
    roles: tuple[str, ...],
    *,
    prefix: str = "d",
    chunk_prefix: str = "c",
) -> tuple[str, list[str]] | None:
    if doc_ids == [] or item_keys == [] or not roles:
        return None
    clauses: list[str] = []
    values: list[str] = []
    for column, selected in (("doc_id", doc_ids), ("item_key", item_keys)):
        if selected is not None:
            clauses.append(f"{prefix}.{column} IN ({','.join('?' for _ in selected)})")
            values.extend(selected)
    # Older cuts can label reference-section entries as body. Correct their query
    # role without changing stored text/chunks/vectors or hiding explicit requests.
    # Only body text is corrected: tables, figures, formulas, footnotes and captions
    # filed under a reference heading (appendix tables after the list) stay themselves.
    reference_heading = (
        f"EXISTS (SELECT 1 FROM json_each({chunk_prefix}.heading_path_json) ref_heading "
        "WHERE trim(unicode_casefold(CAST(ref_heading.value AS TEXT)),"
        "' .:'||char(9)||char(10)||char(13)) "
        f"IN ({','.join('?' for _ in _BIBLIOGRAPHY_HEADINGS)}))"
    )
    clauses.append(
        f"CASE WHEN {chunk_prefix}.role='bibliography' "
        f"OR ({chunk_prefix}.role='body' AND {reference_heading}) "
        f"THEN 'bibliography' ELSE {chunk_prefix}.role END IN ({','.join('?' for _ in roles)})"
    )
    values.extend(_BIBLIOGRAPHY_HEADINGS)
    values.extend(roles)
    if collection is not None:
        clauses.append(
            "EXISTS (SELECT 1 FROM "
            f"json_each(COALESCE({prefix}.collections_json,'[]')) collection "
            "WHERE instr(unicode_casefold(CAST(collection.value AS TEXT)),"
            "unicode_casefold(?))>0)"
        )
        values.append(collection)
    if section is not None:
        synonyms = _SECTION_SYNONYMS.get(
            section.strip().casefold(), (section.strip().casefold(),)
        )
        matches = " OR ".join(
            "instr(unicode_casefold(CAST(heading.value AS TEXT)),?)>0" for _ in synonyms
        )
        clauses.append(
            "EXISTS (SELECT 1 FROM "
            f"json_each({chunk_prefix}.heading_path_json) heading WHERE {matches})"
        )
        values.extend(synonyms)
    return (" AND ".join(clauses), values)
