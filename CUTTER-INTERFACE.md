# Search-to-cutter interface

`belegwerk-search` reads paper stores through Contract A and adapts their text and layout
to the separate `belegwerk-cutter` library. The cutter is a pure function over plain
in-memory values: it performs no file, database or provider I/O. Search owns reading,
indexing, embeddings and persistence.

The adapter is [src/belegwerk_search/build/cut_adapter.py](src/belegwerk_search/build/cut_adapter.py).
It combines the Contract A reader's `PaperData` with the source PDF outline and produces
the cutter's public `CutInput`:

```python
from belegwerk_search.build.cut_adapter import cut_paper, to_cut_input

cutter_input = to_cut_input(paper, source_pdf)
result = cut_paper(paper, source_pdf, domain="research")
```

`CutInput` includes the paper identifier and complete text, units with code-point offsets,
heading candidates from layout/TEI/PDF outlines, bibliography entries, citation markers,
tables, page frames and word boxes. The adapter normalises overlapping ranges and records
partition counters. Unreadable PDF outlines are reported without changing the paper store.

`cut_paper` calls the cutter with `CutConfig(domain=domain)` and returns `PaperCut`, holding
the cutter's `CutResult` and the adapter's normalisation counts. Its chunks keep roles,
ranges, page lists, heading paths and flags. When a chunk supplies override text, search
uses it; otherwise it joins the chunk's paper-text slices with blank lines. Chunk IDs
include the cutter identifier, document identifier, ordinal, ranges and override text.
The search profile records the cutter version so changed cuts use a distinct index.

The selected domain comes from `domain.variant`: `research` is the default and `legal`
is the other supported value. Both use the same public cutter API. The full input,
output and cutting rules are documented in the cutter repository's
[CONTRACT-C.md](https://github.com/michaelzehetleitner/belegwerk-cutter/blob/v0.1.0-alpha.6.1/CONTRACT-C.md).

Preview a paper from your own configured store without modifying that store:

```sh
uv run --locked --no-dev bw-search cut-preview   --store "/path/to/store" --doc "<document-id>" --cutter v4 --json
```

Tests in `tests/test_cut_adapter.py` and `tests/test_cut_domain.py` exercise the boundary
using invented stores. Extend the plain cutter contract when an input is genuinely
missing; keep store reading and provider access on the search side of that boundary.
