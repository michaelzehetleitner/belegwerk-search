# Belegwerk Search

Belegwerk Search reads local paper stores and builds a standalone SQLite index for
each store and indexing profile. It supports lexical, semantic and hybrid search,
with text ranges, page coordinates, citation metadata and on-demand PDF rendering.
Paper stores remain read-only; generated indexes belong in your private data directory.

This public alpha is intended for academic work. Commercial use is permitted under
GNU Affero General Public License version 3 only. Your documents, configuration,
credentials and indexes remain private local data. The first supported installation
is macOS on Apple Silicon; see the companion
[installation guide](https://github.com/michaelzehetleitner/belegwerk-door/blob/v0.1.0-alpha.6.1/INSTALL.md) for the complete application workflow.

## Install

Place `belegwerk-search` beside `belegwerk-cutter`, its local path dependency, then run
from this checkout:

```sh
uv sync --locked --no-dev
uv run --locked --no-dev bw-search --help
```

Each public repository contains ordinary copies of the relevant contracts; the six
public Belegwerk repositories are all that is needed. Search reads the paper-store format in
[CONTRACT-A.md](CONTRACT-A.md); its index and public API are documented in
[CONTRACT-B.md](CONTRACT-B.md). The cutter boundary is described in
[CUTTER-INTERFACE.md](CUTTER-INTERFACE.md).

## Start with local lexical search

Set `BELEGWERK_DATA` to your private data directory outside the application checkouts.
Its `profile.toml` supplies installation-specific paths and switches; the generic
fallback directory is `~/Belegwerk-Daten`. For a library ingested from ordinary files,
a minimal profile includes:

```toml
[paths]
stores = "library/stores"
indexes = "library/indexes"

[library]
store = "my-library"
index_profile = "current"
metadata_source = "files"

[features]
embeddings = "off"

[domain]
variant = "research"
```

Merge these sections with the other components' profile settings; retain any required
OCR-language configuration. See [CONTRACT-F.md](CONTRACT-F.md) for the full format.
`index_profile` names a directory under `library/indexes/<store>/`, here a `current`
link that the other components read as well. After PDF ingestion has created the store,
build the index with the `v4` alias of the current research cutter, point `current` at
the directory it created (once), then check and query it:

```sh
uv run --locked --no-dev bw-search build --profile v4 --no-embed
ln -s "v4-v4@1.2.2__te3l-1024-f32" "$BELEGWERK_DATA/library/indexes/my-library/current"
uv run --locked --no-dev bw-search status
uv run --locked --no-dev bw-search query "repeated measurement" --mode lexical --limit 3
```

Build and query results report measured wall time, counts and provider spend. Repeating
`build` adds new or changed papers. For Zotero metadata, choose `metadata_source = "zotero"`
and configure your own `library.zotero_sqlite`; metadata is read from a copied database.
Embeddings are optional and off by default. The `ollama` option uses the fixed
multilingual `qwen3-embedding:0.6b` model on loopback, requires explicit `--embed`,
and incurs no API spend. OpenAI requires private credentials and
`--embed --max-spend-eur <ceiling>`; it sends selected text externally and can incur
charges. The two providers use separate indexes. See the
[optional embedding instructions](https://github.com/michaelzehetleitner/belegwerk-door/blob/v0.1.0-alpha.6.1/INSTALL.md#10-optional-embeddings)
for setup, index selection and returning to lexical-only operation.

The separate `belegwerk-door` repository exposes this search engine through MCP. The
Python API is available from `belegwerk_search` and `belegwerk_search.api`; application
consumers use the public surface described in Contract B.

## Development

```sh
uv sync --locked
uv run --locked pytest
uv run --locked ruff check src tests
uv run --locked ruff format --check src tests
uv run --locked python scripts/loc.py
```

Tests use invented paper stores, PDFs and provider responses; see
[tests/README.md](tests/README.md).

### For maintainers: privacy check before a public push

Before pushing a public copy, activate its privacy check:

```sh
git config core.hooksPath .githooks
python3 scripts/check_public_release_files.py
```

## Licence and support

Original application material is licensed under GNU Affero General Public License
version 3 only; see [LICENSE](LICENSE). Third-party licences remain applicable to their
own material; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Michael Zehetleitner maintains the project. Use
[GitHub Issues](https://github.com/michaelzehetleitner/belegwerk-search/issues) for bugs
and support.
