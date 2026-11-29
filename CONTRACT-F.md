# Contract F — installation: application, profile and user data

## F.1 Four kinds of material

| Kind | What | Lives in | Seen by |
|---|---|---|---|
| **App** | code, schemas, contracts, generic defaults, text templates, generic docs | the app repositories on GitHub | every user |
| **Profile** | one file per person: identity, paths, ports, switches, domain variant | `<data>/profile.toml` (F.3) | that person |
| **User data** | everything the app produces or manages for one person: stores, indexes, statement store, notes, chains, logs, caches, credentials | the person's data folder (F.2) | that person |
| **Research content** | what a person produces *with* the app: notes, evaluations, graph documents, reports about their corpus | that person's research repositories | that person |

The app repositories hold only the first kind (F.6).

## F.2 The data folder

One per person and machine. Found by `$BELEGWERK_DATA`, else `~/Belegwerk-Daten`.

```
<data>/profile.toml              the profile (F.3)
<data>/credentials/              secrets, mode 700 (e.g. openai.env); read only by the component that needs them
<data>/library/stores/<store>/   Contract A stores (one writer: bw-ingest, A.8)
<data>/library/indexes/          Contract B index root (<store>/<profile dir>/)
<data>/library/grobid/           only when GROBID is on
<data>/aussagewerk/              the Aussagewerk statement store — its own git repository
<data>/viewer/notes/             agent notes read by the Beleg-Viewer
<data>/viewer/chains/            statement chain files
<data>/logs/<component>/         service logs, the door's call log (F.3 [features])
<data>/cache/<component>/        rebuildable caches (page-image witnesses, temporary HTML)
```

- Backing up the data folder backs up everything a person cannot get from GitHub. Indexes and
  caches are rebuildable; stores and the statement store are not.
- Machine-level caches that hold no user data (Hugging Face models, the tiktoken vocabulary,
  `uv` environments) stay where their tools put them.
- A profile may point at an existing private external data location.

## F.3 The profile file

TOML. Every component reads only the sections it needs. Paths are relative to `<data>` unless
absolute; `~` is expanded.

```toml
[person]
name  = "Example Researcher"                  # shown in labels; never stored as a role
email = "researcher@example.org"                  # author of statement-store commits (Aussagewerk dolt + git)
owner_token = "owner"        # role token stored for "the owner"; existing stores may retain "mz"

[paths]                      # optional; defaults as in F.2
stores            = "library/stores"
indexes           = "library/indexes"
aussagewerk_store = "aussagewerk"
viewer_notes      = "viewer/notes"
viewer_chains     = "viewer/chains"
logs              = "logs"
cache             = "cache"

[services]
label_prefix  = "org.belegwerk"   # LaunchAgent labels <prefix>.door / .viewer / .werkbank
door_port     = 8765
viewer_port   = 8791
werkbank_port = 8796

[library]
store           = "library"       # store directory name under paths.stores
index_profile   = "current"       # profile directory name under indexes/<store>/
metadata_source = "files"         # "zotero" | "files" (title = file name, collection = folder) | "none"
zotero_sqlite   = "~/Zotero/zotero.sqlite"   # read only when metadata_source = "zotero"

[features]
embeddings    = "off"             # "off" (lexical only) | "openai" | "ollama" (local paper and statement search)
grobid        = "off"             # "off" | "lrz"
ocr_languages = ["deu"]           # tesseract language codes
door_log      = "off"             # "off" | "on" — the call log records full queries and quotes
door_log_retention_days = 30

[domain]
variant = "research"                 # "research" | "legal" (F.5)

[embeddings.ollama]               # only when features.embeddings = "ollama"
url = "http://127.0.0.1:11434"     # loopback HTTP with an explicit port

[grobid.lrz]                      # only when features.grobid = "lrz"
account     = "…"
host        = "…"
remote_root = "…"
```

### F.3.1 Reading rules

- Precedence: command-line flag > environment variable > profile > generic default.
- A generic default may be a number, a switch or the `research` variant. It is never a
  person's value: no name, e-mail, home path, account or host of a personal account.
- A component that needs a person's value and finds none refuses to start and names the key.
- Unknown keys are ignored, so a newer profile does not break an older component.
- The profile is read at start; a change takes effect on restart.

## F.4 What each component takes from the profile

| Component | Sections |
|---|---|
| `bw-ingest` (pdf2multiview) | `paths`, `library.store`, `features.ocr_languages`, `features.grobid`, `grobid.lrz`, `domain` |
| cutter | `domain` (via the adapter in `belegwerk-search`; the cutter itself stays pure, Contract C) |
| `bw-search` | `paths`, `library`, `features.embeddings`, `embeddings.ollama`, `credentials/` |
| door | `paths`, `services.door_port`, `services.viewer_port` (links offered in the legal brief), `services.label_prefix`, `library`, `features.embeddings`, `features.door_log*`, `domain` |
| Beleg-Viewer | `person`, `paths`, `services`, `library`, `features.embeddings`, `domain` |
| Aussagewerk (door, Werkbank) | `person`, `paths.aussagewerk_store`, `services`, `features.embeddings`, `embeddings.ollama`, `domain` |
| manual installation helpers | all |

## F.5 Domain variants

`research` is the academic-paper workflow. `legal` changes, in the first round:

| Component | What varies |
|---|---|
| door | the brief served to agents, server instructions, citation format (title/court, date, case number, page or margin number instead of "Authors (Year), p.") |
| Beleg-Viewer | the UI string table ("Dokument" instead of "Paper", …), the work label (title, else file name, else doc id) |
| Aussagewerk | statement kinds and term relations (from a per-domain schema template when a store is created), visible labels |
| `bw-search` | document listing without author/year filters |

Later, needing amendments to Contracts A and C: keeping page headers and footers as their own
quotable unit (letterheads, case numbers), legal abbreviation and outline vocabularies,
language-keyed OCR error tells.

## F.6 Protection rules — what never enters an app repository

1. **Person values:** names, e-mail addresses, absolute home paths, account names, hosts of
   personal accounts. They live in a profile.
2. **User data:** stores, indexes, statement dumps, notes, chains, logs, caches, credentials —
   not even git-ignored inside a checkout. They live in the data folder.
3. **Research content:** a person's real document ids, quotations, statements, titles,
   evaluations or reports. Tests use invented fixtures; a check that needs a real library is an
   acceptance check that reads the library from the profile and skips without one.
4. **Check before every push:** each app repository runs a leak check that scans tracked files
   for the current profile's `person` values, its home path and its `grobid.lrz` values, and for
   doc ids present in its library; any hit fails the check.
5. **History:** a repository whose history holds any of 1–3 is never shared; others get a
   repository whose history is clean from its first commit.

## F.7 Existing-data compatibility

Existing stores may retain the legacy owner-role token `mz`. New stores use `owner`; a profile's owner_token controls the role mapping. This token denotes a protocol role, not a public user identity. Choose private external paths before creating stores; never initialize user data inside application checkouts.

## F.8 First release arrangement

The six applications remain separate repositories with one tested manual installation guide in belegwerk-door. Each copy includes the interface contracts it uses as ordinary files. Installation, profiles and generated data are separate. The initial public alpha supports Apple Silicon macOS.

## F.9 Optional local embeddings

The default remains `features.embeddings = "off"`. Explicit `"ollama"` enables
local paper and statement embeddings with the fixed `qwen3-embedding:0.6b` model, 1,024 stored
float32 dimensions, L2 normalization and the Qwen retrieval instruction on queries.
`embeddings.ollama.url` defaults to `http://127.0.0.1:11434`; only this numeric
loopback host, HTTP and an explicit port are accepted. No API key is read and
no remote provider is used as fallback. Ollama and its model are installed separately.

Local and OpenAI vectors use separate model-specific index profiles. A provider
switch requires a matching index and service restart. Local builds use explicit
`--embed`, report zero API spend and resume papers already committed to that index.
They do not require a paid spend ceiling; cross-index `--reuse-from` is unavailable.
Missing models, unavailable servers and oversized input fail explicitly without
silent truncation; lexical search remains available.

Belegwerk's CLI, MCP door and viewer support local semantic/hybrid paper search.
Aussagewerk uses the same shared profile for its own local statement embeddings
and semantic/hybrid reads. Its derived `index.sqlite` keeps model-specific vector
hashes, preserves the other provider's cached vectors and resumes committed batches.
Only changed statement haystacks need new vectors. Local reads report zero API
spend and retain the ordinary status filters and bilingual `--also` ranking.
Waiting drafts, human review and entry are unchanged; building/searching the index
creates no statements or attestations. The `"openai"` option retains its external
provider behavior and private credentials.
