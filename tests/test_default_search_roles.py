"""Default retrieval excludes references on every leg and in term tallies."""

from __future__ import annotations

import pytest

from belegwerk_search import Index
from belegwerk_search.schema import connect_index

from .test_api import FakeEmbedder, _built_index


def prepare_reference(directory, document, legacy):
    connection = connect_index(directory)
    try:
        reference = connection.execute(
            "SELECT rowid,chunk_id FROM chunks WHERE doc_id=? AND role='bibliography'",
            (document,),
        ).fetchone()
        assert reference is not None
        with connection:
            # Give the reference a vector too, so semantic filtering is exercised.
            vector = connection.execute(
                "SELECT embedding FROM vectors LIMIT 1"
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO vectors(chunk_rowid,embedding) VALUES(?,?)",
                (reference[0], vector),
            )
            if legacy:
                connection.execute(
                    "UPDATE chunks SET role='body',retrieval_role='retrievable',node_role='body',"
                    "heading_path_json='[\"References\"]' WHERE rowid=?",
                    (reference[0],),
                )
        return reference[1]
    finally:
        connection.close()


@pytest.mark.parametrize("legacy", (False, True))
@pytest.mark.parametrize("mode", ("lexical", "semantic", "hybrid"))
def test_default_roles_exclude_reference_vectors_and_preserve_explicit_access(
    fixture_store, tmp_path, mode, legacy
):
    directory = _built_index(fixture_store, tmp_path)
    document = fixture_store.documents["plain"]
    reference = prepare_reference(directory, document, legacy)
    index = Index(directory, embedder=FakeEmbedder(2))
    try:
        defaults = index.search('"first source"', mode=mode, doc_ids=[document])
        assert reference not in {hit.chunk_id for hit in defaults}
        assert (
            index.search('"first source"', mode=mode, doc_ids=[document], roles=None)
            == defaults
        )
        references = index.search(
            '"first source"', mode=mode, doc_ids=[document], roles=("bibliography",)
        )
        assert references and {hit.chunk_id for hit in references} == {reference}
        chunk = index.chunk(document, reference)
        assert "First source" in chunk.text
        assert index.text(document, chunk.text_start, chunk.text_end)
        assert index.bibliography(document)
    finally:
        index._close()


@pytest.mark.parametrize("legacy", (False, True))
def test_default_counts_and_exact_phrase_share_reference_exclusion(
    fixture_store, tmp_path, legacy
):
    directory = _built_index(fixture_store, tmp_path)
    document = fixture_store.documents["plain"]
    prepare_reference(directory, document, legacy)
    index = Index(directory, embedder=FakeEmbedder())
    try:
        assert index.search('"first source"', mode="lexical", doc_ids=[document]) == []
        counts = index.term_counts('"first source"', doc_ids=[document])
        assert len(counts) == 1 and counts[0].chunks == 0
        explicit = index.term_counts(
            '"first source"', doc_ids=[document], roles=("bibliography",)
        )
        assert len(explicit) == 1 and explicit[0].chunks == 1
        assert index.search('"method details"', mode="lexical", doc_ids=[document])
        assert index.term_counts('"method details"', doc_ids=[document])[0].chunks > 0
    finally:
        index._close()


def test_only_exact_bibliography_headings_change_query_role(fixture_store, tmp_path):
    import json

    directory = _built_index(fixture_store, tmp_path)
    document = fixture_store.documents["plain"]
    reference = prepare_reference(directory, document, legacy=True)
    connection = connect_index(directory)
    index = Index(directory, embedder=FakeEmbedder())
    try:
        cases = (
            (["References"], True),
            (["Appendix", " REFERENCES: \t"], True),
            (["References", "Publisher's note"], True),
            (["Bibliography."], True),
            (["Literaturverzeichnis:"], True),
            (["Literatur"], True),
            (["References to earlier results"], False),
            (["Cross-references"], False),
            (["Methods", "Publisher's note"], False),
            ([], False),
        )
        for headings, is_bibliography in cases:
            with connection:
                connection.execute(
                    "UPDATE chunks SET heading_path_json=? WHERE chunk_id=?",
                    (json.dumps(headings), reference),
                )
            default = index.search('"first source"', mode="lexical", doc_ids=[document])
            explicit = index.search(
                '"first source"',
                mode="lexical",
                doc_ids=[document],
                roles=("bibliography",),
            )
            body = index.search(
                '"first source"', mode="lexical", doc_ids=[document], roles=("body",)
            )
            assert bool(default) is not is_bibliography, headings
            assert bool(body) is not is_bibliography, headings
            assert bool(explicit) is is_bibliography, headings
            assert (
                bool(index.term_counts('"first source"', doc_ids=[document])[0].chunks)
                is not is_bibliography
            )
    finally:
        index._close()
        connection.close()


@pytest.mark.parametrize("role", ("table", "figure", "formula", "footnote", "caption"))
def test_non_body_chunks_under_reference_heading_stay_searchable(
    fixture_store, tmp_path, role
):
    # An appendix table placed after the reference list is filed under "References";
    # only body text there is reference entries, so the table keeps its own role.
    directory = _built_index(fixture_store, tmp_path)
    document = fixture_store.documents["plain"]
    reference = prepare_reference(directory, document, legacy=True)
    connection = connect_index(directory)
    index = Index(directory, embedder=FakeEmbedder())
    try:
        with connection:
            connection.execute(
                "UPDATE chunks SET role=? WHERE chunk_id=?", (role, reference)
            )
        default = index.search('"first source"', mode="lexical", doc_ids=[document])
        assert reference in {hit.chunk_id for hit in default}
        own_role = index.search(
            '"first source"', mode="lexical", doc_ids=[document], roles=(role,)
        )
        assert reference in {hit.chunk_id for hit in own_role}
        assert not index.search(
            '"first source"',
            mode="lexical",
            doc_ids=[document],
            roles=("bibliography",),
        )
        assert index.term_counts('"first source"', doc_ids=[document])[0].chunks == 1
    finally:
        index._close()
        connection.close()
