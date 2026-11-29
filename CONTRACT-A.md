# Contract A — the `paper.sqlite` reader contract (v1, amended 2026-08-21)

> Public interface specification, provided here as an ordinary file.

## 2. Contract A — the `paper.sqlite` reader contract (v1)

### A.1 Store layout

```
<store>/store-format.json       {"schema": "belegwerk/lean-paper-store.v1",
                                 "documents": "documents", "store_instance_id": "<name>"}
<store>/documents/<doc_id>/paper.sqlite
<store>/documents/<doc_id>/source.pdf
<store>/documents/.staging/     (writer scratch — readers skip it and any non-"zot_" entry)
```

- `doc_id` = `"zot_" + sha256(source.pdf).hexdigest()[:16]`.
- `source.pdf` is the **original** PDF, also on the OCR route .
- Store roots and ancillary data belong in the user data folder described by Contract F. Application repositories contain no corpus, index, Zotero snapshot or GROBID archive.

### A.2 Reader rules

1. Open read-only: `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`. (Without
   `uri=True` the `?mode=ro` is taken as part of a filename and SQLite **creates a stray
   file inside the store**.)
2. Refuse a store whose `store-format.json` `schema` is not `belegwerk/lean-paper-store.v1`.
   Tolerate unknown extra tables and columns.
3. Use tables, never the `lean_component_*` bookkeeping — with one exception (§A.6).
4. A paper may have empty `text` or no `heading` rows;
   that is a per-paper state, not a build failure.
5. All offsets below count **Unicode code points** into the decoded `text`, half-open
   `[start, end)`.
6. **Enumerations in this contract were measured, not declared.** An unlisted value of
   `role`, `source`, `retrieval_role`, `node_role`, `scope_label`, `label_source` etc. is
   *data*: store it, count it in `status`, never refuse the paper. Per-paper failures are
   structural only: a missing public table, undecodable JSON, or a legacy chunk whose
   reconstructed text does not match `payload.text_sha256`. The store is not the reader's
   to police. 

### A.3 Public tables

**`text`** — exactly one row. `utf8 BLOB` = the whole paper's quotable text, UTF-8.
Paragraphs are single-space; units are separated by a blank line; furniture (headers,
footers, page numbers) is excluded. Text length is document-dependent.

**`structure`** — one row per structural record.
`ordinal, record_id (unique), kind, text_start, text_end, parent_id, role, source, payload BLOB,
page_index, source_rotate, source_media_box, source_crop_box, parsed_rotate, parsed_media_box, parsed_crop_box`.

Rows come from **three producers**, named in the `source` column: `docling` (layout and
reading order), `pymupdf4llm` (page layout boxes and headings), `tei` (GROBID). **Offsets
are nullable on every kind** — a row with NULL `text_start` carries no text unit and is
skipped for cutting. **The `role` column is the label**; read it from the column, not from
the payload. 

| kind | source | offsets | payload (JSON) | use |
|---|---|---|---|---|
| `role` | docling | ~75 % of rows; together they cover ≈ 90–98 % of `text` — but they **overlap frequently** (almost all `text`-in-`text`, unrelated by `parent_id`: two emissions of the same region) — *corrected 2026-08-21*; see the normalisation rule in §A.4 | `{content_layer, item, source_ref}`; `item.prov[] = {page_no (1-based), bbox{l,b,r,t, coord_origin:"BOTTOMLEFT"}, charspan}` | **the text units for cutting; the page map.** `role` ∈ text, list_item, section_header, caption, footnote, formula, picture, table, code, title, page_header, page_footer, checkbox_selected/unselected |
| `role` | pymupdf4llm | **never** | `{page_box{bbox, class, index, pos}, page_index (0-based)}` | layout boxes only (≈ 39 % of all role rows); ignore for cutting |
| `heading` | docling · pymupdf4llm · tei | often, not always | docling `{caption, item, level, source_ref}`; pymupdf4llm `{level, page_index, title}`; tei `{attributes, level, tag, text}` — **`level` is top-level in all three**; `role` = `section_header` / `heading_N` / `heading` | heading path. The same heading commonly appears from two or three sources at the **same range** — de-duplicate by `(text_start, text_end)`; prefer docling › pymupdf4llm › tei |
| `section` | tei | never | TEI `div` with its own text | metadata only; never for offsets |
| `table_serialisation` | docling | nearly always | `{caption, serialisation ("Table 1. Row: …"), label, page_index, table_bbox, statements, …}` | searchable table text |
| `figure`, `caption` | docling · tei | sometimes | docling items / TEI elements | optional |
| `furniture_role` | docling | never | docling page_header/footer items | ignore |
| `page_frame` | pdf-page-dictionaries | no; `page_index` column 0-based | `{"schema":"pdf-page-frame-provenance-v1", …}`; columns carry rotate and `<4d`-packed media/crop boxes (PDF points) | page geometry |
| `page_text` | docling | no; `page_index` column 0-based | payload = that page's plain text | page-level lexical, optional |

Every paper has docling `role` rows; some papers
(all OCR route) have no pymupdf4llm rows.

**`references`** — `ordinal, record_id, kind, text_start, text_end, bibliography_entry_id, payload BLOB`.
- `bibliography_entry`: offsets into `text`; payload
  `{"fields": {...}, "source":"grobid-tei", "tei_id":"b1", "coords":"page,x,y,w,h;…"}`.
  **`fields` shapes** : `authors`:
  list of strings as GROBID emitted them (`"A Example"`, 0–n entries;);
  `dates`: list of strings, 95 % exactly `YYYY`, some `YYYY-MM[-DD]`, ~0.5 % noise —
  **year = the first 4 characters of `dates[0]` only when they match `^\d{4}$`, else NULL**;
  `titles`: list of strings — `titles[0]` is the work's title, `titles[1]` 
  is the container (journal/book) title; `identifiers`: dict of lists keyed `doi`, `pmid`,
  `pmcid`, `arxiv`, `issn`, `unknown`; `raw_text`: the entry as one string. Readers derive
  `title = titles[0]`, `venue = titles[1]`, `year` as above, `doi = identifiers.doi[0]`,
  and keep `authors` as a JSON list; nothing else is promised.
- `citation_marker` : offsets of the in-text marker; `bibliography_entry_id`
  = `record_id` of the entry; payload `{"text":"Example Author's (2026)", "target":"#b1", …}`.
- **Offsets are nullable here too**: ≈ 17 % of bibliography entries and ≈ 4 % of citation
  markers carry none ; such rows are metadata only.

**`receipt`** — exactly one row. Use: `source_sha256`, `route` (`native` / `ocr`), `parsed_pdf_sha256`, `recipe_version` (e.g. `v5-attested-compound-hyphens`,
`v4-page-quality`), `zotero_library_id`, `item_key` (may be NULL),
`attachment_key`, `built_at` (ISO-8601), `quality_verdicts`
JSON with keys `text_layer{verdict,score,…}`, `page_quality{pages}`, `assembly`, `grobid`,
`grobid_pool`, `references`. `engine_versions` JSON is informational.

*Interface addition:*
the receipt gains two nullable columns, written by `bw-ingest` and never changed afterwards:
`source_name` — the file name the PDF had when it was ingested (e.g. `Bescheid 2025-03-01.pdf`),
always set by new ingestions; `source_folder` — that file's folder relative to the intake root
given to `bw-ingest` (`/`-separated, `""` for the root itself), NULL when no root was given.
Stores built before the amendment have neither column: readers treat a missing column as NULL.
A PDF ingested twice under different names keeps the name of its first ingestion (the doc_id is
its content hash). Both values are user data (Contract F §F.1), never copied into an app repository.
*Interface addition:* `source_name` and `source_folder` are stored in
Unicode NFC. A third nullable column `source_root` holds the absolute path of the intake root
(NULL when none was given), so one store can hold several intake folders; a folder intake reports
changed and missing files only against documents with the same `source_root`.

### A.4 Derivations every reader is expected to perform itself

- **Page(s) of a range `[s,e)`**: the **docling** `role` rows with offsets and
  `text_start < e and text_end > s`; pages = `{prov.page_no - 1 for prov in item.prov}`
  over those rows (pymupdf4llm rows have no offsets and do not take part). (Do not map
  `charspan` to absolute offsets — it is relative to the item's own text, which may
  differ from the stored slice after normalisation.)
- **Heading path of an offset `o`**: take `heading` rows **with offsets**, de-duplicated
  by range (docling › pymupdf4llm › tei), ordered by `text_start`; maintain a stack keyed
  by `payload.level`; the stack at the last heading with `text_start ≤ o` is the path.
- **Bibliography exclusion**: `bibliography_entry` ranges are reference text; index
  them as their own chunks with a `bibliography` role (searchable, flagged), never
  fused into body chunks.
- **Normalising ranges into a partition (added 2026-08-21 after the overlaps were measured).**
  The store's ranges are *claims from several producers* and overlap; a cutter needs a
  partition. The reader/adapter derives it deterministically — the cutter never sees overlaps:
  1. *Units*: take docling `role` rows with offsets, sorted by `(text_start asc, text_end desc)`;
     sweep with a cursor = end of the last kept range; a row ending at or before the cursor is
     **dropped** (`dropped_contained`); a row starting before the cursor is **clipped** to start
     at the cursor (`clipped_partial`), keeping its own label; everything else is kept. The
     earlier/longer range wins — the union of text is preserved, paragraphs are not fragmented.
  2. *Bibliography entries*: the same sweep among themselves (`clipped_bibliography`); *table
     regions* likewise among themselves (`clipped_table`) — overlapping `table_serialisation`
     ranges occur, and the cutter rightly refuses them as a caller bug.
  3. *Across kinds*: a `table_serialisation` region owns its characters over bibliography
     entries and over units; a bibliography entry owns its characters over units. Units are
     clipped around them (split into before/after pieces if needed, label kept; empty pieces
     dropped). Headings are candidates, not ranges, and are never clipped.
  4. Every drop/clip is counted and reported (preview output and build aggregates).
  5. *PDF outline (pypdf)*: a `source.pdf` whose outline cannot be read (malformed, encrypted,
     absent) yields **no** `pdf_outline` candidates and a count `outline_unreadable` — never a
     failed paper.
- **Page geometry**: `page_frame` row for `page_index` gives rotate and
  `struct.unpack("<4d", parsed_media_box)` → `(x0, y0, x1, y1)` in PDF points.

### A.5 Optional table — `tokens` (word boxes)

Exactly one row: `encoding = "bwt1-le-f64-u32"`, `token_count`, `packed BLOB`:
header `struct "<4sI"` = `(b"BWT1", count)`, then `count` records `struct "<I4dII"` =
`(page_index 0-based, x0, y0, x1, y1, text_offset, text_length)` with the rectangle in
PDF points, **top-left origin** (pymupdf convention; *verified*: the title line is
y ∈ [32.65, 42.04] on a 793.7-pt page where docling's BOTTOMLEFT bbox is
[751.7, 760.9]); `text[text_offset : text_offset+text_length]` is the word. Use: exact highlight rectangles for a viewer; not needed
for search.

### A.6 Bootstrap-only — the legacy cut and its vectors

These may be present in stores built with earlier versions; there they let the first index be built **with zero embedding
spend**. No new writer will produce them; the search repo imports them once under the
profile `legacy-v3` and may later delete that profile.

- **`chunks`** — `chunk_id (sha256 hex), ordinal, text_start, text_end, text_ranges BLOB, payload BLOB`.
  `text_ranges` = `struct "<I"` count, then count × `struct "<QQ"` `(start, end)`
  code-point ranges (a chunk may be multi-range). **Chunk text** =
  for each range in order: take `text[start:end]`, remove lines matching
  `(?m)^\[§\s+([^\]\n]+)\][^\S\n]*(?:\n|$)`, `.strip()`, drop if empty; join the parts
  with `"\n\n"`. *(Verified: reproduces `payload.text_sha256`; plain concatenation does not.)*
  Payload JSON keys *(values as measured)*:
  `chunking_version` = `contract-v3-paragraph-fusion`; `retrieval_role` ∈ **`retrievable`,
  `bibliography_reference`**; `node_role` ∈ body, footnote, table, caption, reference,
  formula, figure_interior, page_header, page_footer; `scope_label` ∈ body, abstract,
  back_matter, reference_list, mixed; `scope_label_source` ∈ classifier, tei, mixed;
  `label_source` ∈ docling, grobid, pymupdf4llm, pp-doclayout-v2, text_heuristic;
  `section_path` (list of strings); `reference_entry_id` (nullable); `text_sha256`.
- **Vectors** — the single permitted look at bookkeeping:
  `SELECT version_id FROM lean_component_heads WHERE stream_id='vectors'` →
  `SELECT payload FROM lean_component_versions WHERE stream_id='vectors' AND version_id=?`
  → JSON `{"schema":"belegwerk/lean-vector-signal-payload.v2", "chunks_version_id",
  "vectors":[{"chunk_id", "embedding_base64", "returned_model":"text-embedding-3-large",
  "vector_key", "vector_sha256", …}]}`. `embedding_base64` decodes to **3,072 × float32
  little-endian, unit norm**.
  **The embedding input was the chunk text verbatim** (identity function),
  except a few chunks that exceeded the model's input
  cap and were head-truncated — a query embedded with the same model is directly
  comparable. Decode cost: **6 ms per paper CPU**
  — the import is disk-bound.

### A.7 Change policy

Additive only. Breaking change ⇒ new `schema` string in `store-format.json`, announced
to the search repo before the first paper is written under it. The search repo refuses
unknown schemas (A.2.2) — loudly, with the string it saw.

### A.8 Ownership 

The library has **one writer**: `bw-ingest` (`belegwerk-pdf2multiview`), including its
`grobid finish` step that updates `paper.sqlite` in place. Every writing run takes an
exclusive lock file `<store>/.writer.lock` (pid + started-at inside) for its whole duration
and refuses to start while another holds it; a stale lock (dead pid) is reported and may be
cleared by the operator (the person who runs the installation) only. Papers appear by atomic directory swap (validate in
`documents/.staging/`, then rename), so a reader never sees a half-written paper.

Readers (`belegwerk-search` and anything else) open `paper.sqlite` with `?mode=ro&uri=True`
and must tolerate a paper appearing, disappearing or being swapped between two steps of a
walk — `build` treats that as "re-index next run", never as an error. Readers never write
under a store root (A.2.1).

---
