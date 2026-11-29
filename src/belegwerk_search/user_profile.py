"""Read installation-specific search settings from the private data profile.

This is <data>/profile.toml, separate from an index profile directory. Relative
paths resolve from the data folder and unknown keys are ignored. Embeddings are
off by default; missing required installation values cause a refusal naming the
key. The profile also supplies metadata source and cutter domain."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .ollama import DEFAULT_URL, validate_url

DATA_FOLDER_DEFAULT = "~/Belegwerk-Daten"
METADATA_SOURCES = ("zotero", "files", "none")
EMBEDDINGS = ("openai", "off", "ollama")
DOMAINS = ("research", "legal")


@dataclass(frozen=True)
class UserProfile:
    data_folder: Path
    path: Path  # <data>/profile.toml; need not exist
    stores: Path  # paths.stores
    indexes: Path  # paths.indexes — the Contract-B index root
    store: str | None  # library.store, a directory name under `stores`
    index_profile: str | None  # library.index_profile, under indexes/<store>/
    metadata_source: str  # library.metadata_source
    zotero_sqlite: Path | None  # library.zotero_sqlite
    embeddings: str  # features.embeddings
    ollama_url: str = DEFAULT_URL
    domain: str = "research"  # domain.variant: the cut (Contract C) of a "v4" build

    @property
    def store_root(self) -> Path | None:
        return self.stores / self.store if self.store else None

    @property
    def credentials(self) -> Path:
        return self.data_folder / "credentials"


def find_data_folder() -> Path:
    """`$BELEGWERK_DATA`, else `~/Belegwerk-Daten` (F.2)."""
    return Path(os.environ.get("BELEGWERK_DATA") or DATA_FOLDER_DEFAULT).expanduser()


def read_user_profile(data_folder: str | Path | None = None) -> UserProfile:
    """Read `<data>/profile.toml` if present; ValueError names a malformed key."""
    data = Path(data_folder).expanduser() if data_folder else find_data_folder()
    path = data / "profile.toml"
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc

    def value(section: str, key: str, choices: tuple[str, ...] = ()) -> str | None:
        table = raw.get(section, {})
        found = table.get(key) if isinstance(table, dict) else None
        if found is not None and not isinstance(found, str):
            raise ValueError(f"{path}: {section}.{key} must be a string")
        if found is not None and choices and found not in choices:
            raise ValueError(
                f"{path}: {section}.{key} must be one of {', '.join(choices)}, "
                f"not {found!r}"
            )
        return found

    def place(text: str) -> Path:
        return data / Path(text).expanduser()  # an absolute path stays absolute

    embeddings_table = raw.get("embeddings", {})
    local = (
        embeddings_table.get("ollama", {}) if isinstance(embeddings_table, dict) else {}
    )
    try:
        local_url = validate_url(local.get("url", DEFAULT_URL))
    except AttributeError as error:
        raise ValueError("embeddings.ollama must be a table") from error
    zotero = value("library", "zotero_sqlite")
    return UserProfile(
        data_folder=data,
        path=path,
        stores=place(value("paths", "stores") or "library/stores"),
        indexes=place(value("paths", "indexes") or "library/indexes"),
        store=value("library", "store"),
        index_profile=value("library", "index_profile"),
        metadata_source=value("library", "metadata_source", METADATA_SOURCES)
        or "zotero",
        zotero_sqlite=place(zotero) if zotero else None,
        embeddings=value("features", "embeddings", EMBEDDINGS) or "off",
        domain=value("domain", "variant", DOMAINS) or "research",
        ollama_url=local_url,
    )
