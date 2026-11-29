# Contract B — `belegwerk-search` (v1)

> Public interface specification, provided here as an ordinary file.

## 3. Contract B — `belegwerk-search`

### B.1 Purpose, scope, non-goals

One sentence: *given one or more paper stores (contract A), produce an index directory
that answers lexical, semantic and hybrid queries with citable locators, incrementally,
at a cost that is printed.*

Non-goals (v1): identity records or digests, receipts, catalogue monolith, per-paper state
machine beyond one `documents` table, migration of any existing projection, re-ingest,
re-ranking models, a UI.

### B.2 Inputs

1. Store root(s) per contract A.
2. Optional Zotero metadata: a **copy** of `zotero.sqlite` (never the live file),
   joined on `receipt.item_key` → title, creators, year, collections (§B.10).
3. `OPENAI_API_KEY` — only when a profile needs vectors that neither the store nor a
   `--reuse-from` index can supply.

### B.3 Profiles and index layout

A **profile** = `{cutter: "<name>@<version>", embed_model, dims_stored, vector_dtype}`,
spelled as a directory name, e.g. `legacy-v3__te3l-1024-f32`, `para-v1__te3l-1024-i8`.

```
<index_root>/<store_instance_id>/<profile_id>/
    index.sqlite      everything the door needs (standalone — the store is not opened at query time)
    profile.json      the profile, the store root and schema it was built from, build numbers (§B.8 outputs)
    build.log         progress lines of every build/add, append-only
```

The index is **standalone**: it carries the full text of every paper, the chunk texts,
the page map and heading paths, so it can be copied to another machine. The store is
needed for builds and for `source.pdf` only.

### B.4 Index schema (`index.sqlite`)

```
documents(doc_id PK, item_key, attachment_key, source_sha256, route, built_at, recipe_version,
          text_len, paper_sqlite_bytes, paper_sqlite_mtime,       -- change detection
          state CHECK IN ('indexed','lexical_only','empty_text','failed'), error,
          title, authors_json, year, collections_json,            -- from Zotero side-input, nullable
          indexed_at, text BLOB)                                  -- full text (standalone)
chunks(rowid, doc_id, chunk_id, ordinal, text_start, text_end, text, role, heading_path_json,
       pages_json, UNIQUE(doc_id, chunk_id))
chunks_fts  FTS5(text, content='chunks', content_rowid='rowid', tokenize='unicode61 remove_diacritics 2')
vectors     vec0(chunk_rowid INTEGER PRIMARY KEY, embedding float[dims] | int8[dims])   -- L2 over unit vectors ≡ cosine
bibliography(doc_id, entry_id, text_start, text_end, authors_json, year, title, raw_text)
meta(key, value)   -- profile, schema version, counts
```

Word-index sameness rule: `chunks_fts` receives each chunk's text through Unicode compatibility normalisation (NFKC), and query words pass through the same rule; `chunks.text` and `documents.text` stay exactly as the store delivered them. A ligature (ﬁ), a math-italic letter (𝑥) or a superscript digit (²) is thus found by the plain letters and digits a reader types. `meta` records `lexical_fold = nfkc`; an index without it is refilled once when next opened for writing.

Change detection: a paper is re-indexed when `(paper_sqlite_bytes, paper_sqlite_mtime,
built_at)` differ from the row; removed from the index when its directory is gone
(`build --prune`).

### B.5 Operations (CLI `bw-search`, all also callable from Python)

| command | behaviour |
|---|---|
| `build --store R --index D --profile P [--workers N] [--reuse-from D2] [--max-spend-eur X] [--prune]` | idempotent, incremental: walks `documents/`, indexes new/changed papers only; per-paper transaction; failure ⇒ `state='failed'` + `error`, never an abort; progress line ≤ every 30 s with done/total/rate/ETA; prints spend estimate (tokens × price, minus reuse hits) **before** embedding and refuses to start above `--max-spend-eur`; SIGTERM-safe (rerun resumes). |
| `add --doc <doc_id>` / `remove --doc <doc_id>` | single-paper variants of the above |
| `status [--json]` | profile, documents by state, chunks, vectors, bytes, last build numbers — the §B.8 readout |
| `query "<text>" [--mode lexical\|semantic\|hybrid] [--limit 20] [--doc …] [--item-key …]` | hybrid = reciprocal-rank fusion of FTS5 BM25 and vector KNN; prints latency |
| `chunk <doc_id> <chunk_id>`, `quote <doc_id> "<text>"` | chunk with locator; find a quote (exact, then normalised for whitespace, diacritics and Unicode compatibility forms such as ligatures) → ranges + pages |
| `metadata --zotero-sqlite <copy>` | fills title/authors/year/collections by `item_key`. **Since 2026-08-21 `build`/`add` run this step themselves** (`--zotero-sqlite`, default `$BW_ZOTERO_SQLITE` else `~/Zotero/zotero.sqlite`, a private file copy is taken); a build that leaves papers with an item key and no metadata **and had no source** exits 2 — the step cannot be skipped silently. `--max-spend-eur` bounds **this run's** spend (not the index total). |

### B.6 Embedding and vector policy

- Model `text-embedding-3-large`; request the full 3,072 dims; truncate locally to
  `dims_stored` and L2-normalise (Matryoshka property; OpenAI reports the 256-d head
  still beats full ada-002 on MTEB; verify on §B.9, never assume). Query vectors are
  produced identically.
- Default profile for the first build: **`legacy-v3__te3l-1024-f32`** — legacy chunks
  (A.6), imported vectors truncated to 1,024 float32 (4 KB/chunk). Exact,
  simplest. An `int8` variant (a quarter of the size) is a later step gated on the §B.8 checks.
- Reuse before buy: `--reuse-from` copies the vector of any chunk whose
  `sha256(chunk text)` matches in another index of the same `embed_model`; the store's
  own payloads (A.6) are the first reuse source. Only genuinely new text is sent to the
  provider, in batches, with concurrency, with the spend printed.
- Chunks above the provider's input cap are head-truncated to the cap with a recorded
  `truncated=1` flag.

### B.7 Public Python API — the door's only dependency

```python
from belegwerk_search import open_index, Index, Hit, Chunk, Document, Locator, Status

idx: Index = open_index("<index_root>/<store>/<profile>")        # ≤ 2 s, no verification walks

idx.search(query: str, *, mode: str = "hybrid", limit: int = 20,
           doc_ids: list[str] | None = None, item_keys: list[str] | None = None) -> list[Hit]
# Hit: doc_id, chunk_id, score, rank, lexical_rank | None, semantic_rank | None,
#      snippet, pages: list[int], heading_path: list[str], item_key | None, title | None

idx.chunk(doc_id, chunk_id) — `chunk_id` may be a unique prefix of ≥ 8 hex characters (2026-08-21) -> Chunk       # text, text_start, text_end, role, pages, heading_path
idx.document(doc_id) -> Document           # doc_id, item_key, title, authors, year, route, state,
                                           # text_len, page_count, source_pdf: Path | None
idx.text(doc_id, start: int, end: int) -> str            # context window from the standalone full text
idx.find_quote(doc_id, quote: str) -> list[Locator]      # Locator: text_start, text_end, pages, exact: bool
idx.bibliography(doc_id) -> list[dict]
idx.status() -> Status                                    # the §B.8 readout as a dataclass

# --- Public API extension ---
idx.search(query, *, mode="hybrid", limit=20, doc_ids=None, item_keys=None,
           collection: str | None = None,        # restrict to papers in a Zotero collection (case-insensitive substring on collection names)
           section: str | None = None,           # restrict to chunks whose heading path contains it (case-insensitive; synonyms:
                                                 #   method→{method, methods, materials and methods, methode, methoden}; results; discussion;
                                                 #   introduction→{introduction, einleitung}; conclusion; abstract)
           roles: tuple[str, ...] | None = None  # None = default set WITHOUT bibliography: ("body","table","figure","formula","footnote","caption");
          ) -> list[Hit]                         #   pass an explicit tuple (e.g. ("bibliography",)) to include reference entries
# Filters apply BEFORE ranking on both legs (never post-hoc on the top-k).
idx.papers(*, author: str | None = None, title: str | None = None, year: int | tuple[int, int] | None = None,
           collection: str | None = None, doc_ids: list[str] | None = None, limit: int = 50) -> list[Document]
#   author/title: case-insensitive substring (any creator name / the title); year: exact or inclusive range; at least one filter required
idx.collections() -> list[tuple[str, int]]               # (collection name, paper count), sorted by name — discovery hook for agents
# Document gains: collections: list[str], venue: str | None, doi: str | None, chunk_count: int

# --- Public API extension ---
idx.locate(doc_id: str, start: int, end: int) -> Geometry
# Geometry: doc_id, pdf_sha256 (sha256 of documents/<doc>/source.pdf), page_count,
#   pages: list[PageGeometry]; PageGeometry: page_index (0-based), page_label (str, page_index+1
#   unless a printed label is known), width, height (PDF points), rects: list[[x0,y0,x1,y1]]
#   (word boxes from Contract A.5 tokens overlapping [start,end), PDF points, TOP-LEFT origin),
#   union: [x0,y0,x1,y1]. Raises KeyError for unknown doc; returns pages=[] when the store has
#   no tokens table (A.5 is optional) — never invents rectangles.
# Document gains: source_pdf_sha256: str | None, route: str ("native" | "ocr"), recipe_version: str
# Hit and Chunk gain: flags: list[str] (the cutter/adapter flags stored per chunk)
idx.search(..., per_doc: int | None = None)   # at most per_doc hits per doc_id, applied before the
#   top-k cut on the fused ranking (discovery breadth); None = today's behaviour

# --- Public API extension ---
idx.search(..., also: list[str] | None = None)  # further phrasings of the same query for the semantic leg only:
#   each phrasing runs its own kNN and a chunk stands by its best rank on any list, ties by the sum of its
#   ranks — the first of every phrasing comes first. Reason: the model ranks a chunk in the query's language
#   above one in the other language whatever they say (measured on a bilingual library: the hits came in the
#   query's language, both ways), so the German query carries the English wording in `also` or the other way
#   round. Not the best cosine (query-language scale) and not RRF (rewards standing on both lists, which a
#   passage in one language never does). The lexical leg, all_terms and the terms tally stay on `query`;
#   blank phrasings are dropped; None = today's behaviour. Query metrics sum the tokens of every phrasing.

# --- Public API extension ---
#     Contract A store at call time — no index change; the search repo implements, the door consumes) ---
idx.sections(doc_id: str) -> list[Section]
# Section: index (0-based, document order), heading_path: list[str], text_start, text_end,
#   pages: list[int], chunk_count. Derived from the document's chunks: consecutive chunks with the
#   same heading_path form one section; chunks without a heading path attach to the preceding
#   section (or to index 0 if none precedes); bibliography chunks form their own final section
#   "References" when present. [] for a document without chunks. ≤ 50 ms per document.
idx.tables(doc_id: str) -> list[TableInfo]
# TableInfo: index (0-based, document order), label: str | None, caption: str | None,
#   page_index: int, page_label: str, bbox: [x0,y0,x1,y1] (PDF points, the same space as
#   locate() rects), rows: int, columns: int, cells: int,
#   header_quality: "marked" | "inferred" | "missing"
#   Source: structure rows kind='table_serialisation' (Contract A, docling): payload caption,
#   label, page_index, table_bbox, statements[{cell_bbox, page_index, text}],
#   column_header_source, row_header_source. [] when the paper has none.
idx.table(doc_id: str, index: int) -> Table
# Table: the TableInfo fields + row_headers: list[str], column_headers: list[str],
#   cells: list[Cell]; Cell: row: int, column: int, row_header: str, column_header: str,
#   value: str, bbox: [x0,y0,x1,y1], page_index. Parsed from each statement's text
#   "Table <label>. Row: <row path>. Column: <column path>. Value: <value>." (paths joined by
#   " › ", either may be empty) with row/column indices from the cell_bbox order.
#   header_quality: "marked" when both *_header_source are "marked"; "inferred" when one is;
#   "missing" when the column header is empty for more than 20 % of cells. A table with
#   inferred or missing headers is still returned (the door adds a hint; it is citable).
#   Raises IndexError for an unknown index. ≤ 50 ms per table.

# --- Public API extension ---
#     belegwerk-search for rendering) ---
idx.render(doc_id: str, page_index: int, rects: list[list[float]] | None = None, *,
           dpi: int = 150, crop: str = "region", margin_pt: float = 36.0) -> Rendering
# Rendering: png: bytes, page_index, page_label, width_px, height_px, clip: [x0,y0,x1,y1]
#   (PDF points, crop-box space), pdf_sha256. Renders documents/<doc>/source.pdf page
#   page_index with every rect filled translucent yellow (alpha ≈ 0.35, 1 pt padding), nothing
#   else drawn. crop="region": the union of rects widened to the page's text-column extent on
#   that page and ± margin_pt, never less than three text lines above and below; crop="page":
#   the whole page. rects=None renders the page without highlight. ≤ 150 ms per page at 150 dpi.
# CORRECTION to V1 Geometry: PageGeometry.width/height are the CROP-BOX size (PyMuPDF
#   page.rect — the space the token rects are measured in), not the media box. Measured
#   2026-08-23: an illustrative PDF media box 684×864, crop box 612×792, rects in crop-box space.
# --- Public API extension ---
# Two invented editions of a work may share text while differing in typography and metadata.
idx.twins(doc_id: str) -> list[Twin]
# Twin: doc_id, title, year, doi, collections, text_len, containment (0.0-1.0, the share of this
#   document's 8-grams present in the twin, computed on demand), edition_of_record: bool.
#   A twin is another document with the same normalised title (case- and whitespace-folded) and
#   an overlapping author surname whose text length is within 10 % — an edition of the same work,
#   not a citation of it. Containment is computed only for candidates that pass those cheap
#   filters (≤ 300 ms per document; [] for the overwhelming majority of papers).
#   edition_of_record: exactly one member of a twin group is marked — the one carrying a DOI,
#   else the most recent year, else the longest text. Deterministic, so two callers agree.
# No index change: twins() reads the documents table, and the text only for candidates.
# --- Public API extension ---
# Printed folios are recovered from header/footer structure; PDF position alone is insufficient.
idx.pagination(doc_id: str) -> Pagination
# Pagination: fit (a: int, b: int) for printed = a*page_index + b (a=2 for two-up scans),
#   support: int (pages backing the fit), kind: "arabic" | "roman" | "prefixed", prefix: str | None,
#   pages: dict[int, PrintedPage] for the HIGH-CONFIDENCE band only.
# PrintedPage: page_index (0-based), printed_page (str — "1429", "S174", "iv", "124-125" when a=2),
#   source: "folio" | "series", basis: "read" (a number in that page's own furniture equals the
#   fitted prediction).
# HIGH BAND ONLY. A page qualifies when a number read from ITS OWN furniture equals the fitted
#   prediction and the fit is supported by >= max(3, 20 % of pages). Nothing else is returned:
#   the accuracy measured in one library for the weaker bands is 55 % and 38 %, close enough to a coin toss to
#   poison a citation. An absent entry means "no recoverable printed number", never a guess, and
#   page_index+1 is NEVER returned under the name of a printed page.
# Zotero preference: Document gains `pages: str | None`, the Zotero page
#   range imported with the other metadata (venue, doi). When it exists and the read folio falls
#   OUTSIDE it, the folio is the publication's self-pagination (Frontiers "03", PLOS "6 / 13", a
#   Science reprint "2 of 3"): printed_page is then computed from the range — start + (page_index
#   - first_page_index_of_the_work) — and source is "series". When the folio falls inside the
#   range, or no range exists, the folio wins and source is "folio". Measured baseline (one library): the
#   fitted intercept equals the Zotero start in 59.3 % of the documents where both exist.
# /PageLabels is NOT authoritative and must not be used: in one measured library present on 43.8 %
#   of PDFs, of which 37.7 % are the trivial 1..N identity; where it disagreed with a high-band
#   folio, the folio was right in every case checked.
# No index rebuild: pagination() reads `structure` rows that already exist. The metadata import
#   gains one column; re-importing does not touch chunks or vectors.
```

Anything not listed here is private. The door imports `belegwerk_search` and nothing
else from this repository.

### B.8 Cost and behaviour acceptance tests

Report actual wall time, rows, bytes and embedding spend for the selected fixture or user-authorized acceptance corpus. These are implementation targets, not claims about a shipped corpus.

| Check | Requirement |
|---|---|
| Cold index open | At most 2 seconds |
| Warm lexical queries | Median at most 1 second for realistic queries; at most 3 seconds for full-chunk queries |
| Semantic/hybrid queries | Median at most 1.5/1.8 seconds including provider calls, when enabled |
| Progress | Print progress at least every 30 seconds and measured ETA on long builds |
| Reader isolation | Building from invented fixtures leaves the source store unchanged |
| Kill safety | Interrupted builds resume; SQLite integrity passes; no duplicate chunks |
| Embedding budget | Print spend estimate before embedding and honour --max-spend-eur |

Large-corpus build/index-size and truncation-quality measurements require an explicitly selected external acceptance corpus. No private baseline corpus or earlier measurement is bundled.

### B.9 Quality — the operator's remit 

Retrieval quality is judged by the operator (the person who runs the installation) **in use,
informally**: no golden set, no harness, no hit@k gate, no calibration work by the project. The search repo's only duty here
is to make judging cheap: every hit carries doc, title, pages, heading path and snippet;
`query --explain` shows the lexical and semantic ranks behind a hybrid hit. Which cutter
or profile becomes the door's default is the operator's call.

### B.10 Zotero metadata side-input

`metadata --zotero-sqlite <copy>` reads `items`, `itemData`, `itemDataValues`, `fields`,
`creators`/`itemCreators`, `collectionItems`/`collections`, joins on `items.key =
receipt.item_key`, fills `documents.title/authors_json/year/collections_json`. Papers
without an `item_key` stay searchable without metadata. Never open the live Zotero
database; copy first.

### B.11 Size and dependencies

Keep modules readable and validate line budgets with scripts/loc.py. Current development budgets: each Python module at most 700 lines excluding tests; search core 5,600 and build package 1,200; door 3,000; cutter 3,500. These are maintenance budgets, not public performance measurements. Runtime dependencies and exact versions are declared by each application's pyproject.toml and uv.lock. The search reads the public cutter package and Contract A fixtures; it does not import ingestion internals.

---

### V6 extension — the door stops exposing the singular `page_label` 

`PageGeometry.page_label` and `TableInfo.page_label` are defined as `page_index + 1` *unless a
printed label is known*, where "known" may mean a `/PageLabels` string — which the pagination
extension (§B.7) already rejected as an authority on the printed folio. So the singular field can carry a value
that reads like a printed page and is not one, sitting in the same record as a correct
`printed_pages`. Two adjacent fields that look alike and mean different things are exactly what
produced the page defect this extension closes.

The search API keeps the field; **the door stops emitting it anywhere.** `witness()` pages,
`tables()` entries, the `table()` header and its cells, and the geometry pages `read()` and
`cite()` return under `with_geometry`, all report `printed_pages` and, where a reader needs the
position in the file, `pages` — never `page_label`. The geometry case was the worst of them:
a `cite()` that correctly returned "Example Author (2026), p. 2" also returned a geometry page
carrying `page_label` "5". Measured cause: in one research
project, recorded pages were wrong because a PDF position had been read as a printed page.

### V7 extension — every search reports a per-term chunk tally 

A lexical search is OR over its terms. The commonest term can therefore carry the whole
result set while a rare one matches nothing, and the caller cannot tell which without
opening every hit. Measured on one library: `Ichstärke Ich-Stärke Ichkraft` returned ten
hits, **none** of which held any of the three terms — the hyphen split `Ich-Stärke` into
two independent atoms and `"Ich"` matches nearly every German chunk. The compound was not
absent: `Ichstärke` stood in several chunks of several documents. The failure therefore hides
**presence** as readily as absence, and is invisible to any reader who trusts the count.

The query fix (one whitespace-delimited fragment is one phrase atom, not several OR atoms)
took the same query from 0/10 to 10/10 hits carrying the term, and is query-side only — no
reindex. It is not sufficient on its own: a genuinely multi-word query is still OR-ed.

```python
idx.term_counts(query, *, doc_ids=None, item_keys=None, collection=None,
                section=None, roles=None) -> tuple[TermCount, ...]
# TermCount: term (str — the atom as lexical_query() reads it), chunks (int)
# One COUNT per term against the same FTS table, under the same filters as search(), so the
#   numbers answer for the corpus the hits came from.
```

The door emits this as a top-level `terms` block on **every** `search` response, in every
mode. Always, not only when a term is zero: a zero-only report would still conceal a term
matching two chunks beside one matching twenty thousand, which is the same failure one step
further along. Semantic mode is included precisely because that is where a caller cannot
otherwise see whether the word is in the corpus at all. `terms` is `[]`, never an error, if
the engine predates the call.

The `search` tool description had two words of headroom against the door's 120-word budget,
so the clause there is minimal (`Lexical ORs the terms; terms counts each (0=absent):`) and
the discipline sits in `BRIEF.md` §honesty, beside the standing rule that an absence claim
may never rest on lexical search alone.

### V8 extension — the door exposes `all_terms` 

V7 made a term that matched nothing visible. It gave the caller nothing to do about it:
`belegwerk_search.Index.search` already takes `all_terms`, but the door's `search`
never forwarded it, so an agent could read `Ichkraft: 0` beside ten hits and still had
no way to ask for chunks carrying every term of the query.

```python
search(..., all_terms: bool = False)   # forwarded to Index.search(all_terms=...)
# OR over the terms by default, unchanged. all_terms=true ANDs them, so every term of
#   the query must occur in the same chunk.
# Forwarded only when true, so the TypeError path of an engine without all_terms still reads a
#   plain search as plain — a door built against an older engine keeps working.
```

`BRIEF.md` §honesty now tells the caller when to reach for it: a term reading 0, or one
term plainly carrying the result set. The `search` tool description was at exactly the
door's 120-word budget, so it carries only the clause `Lexical ORs the terms unless
all_terms`; the reasoning lives in the brief.

This does not make an absence claim safe on its own. `all_terms=true` is still lexical
and still token-exact — *Polizei* does not match *Polizisten* — so the standing rule
holds: one hybrid search at the same scope with `fallback=false`, and both hit counts
recorded.
