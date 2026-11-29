from __future__ import annotations

from pathlib import Path

import pytest

from .fixture_store import FixtureStore, create_fixture_store


@pytest.fixture(autouse=True)
def isolated_data_folder(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A data folder per test: no test reads the person's profile (F.6).

    Its profile only switches embeddings on (the generic default is off), so the
    semantic tests run against their fake embedders as before.
    """
    folder = tmp_path_factory.mktemp("belegwerk-data")
    (folder / "profile.toml").write_text('[features]\nembeddings = "openai"\n')
    monkeypatch.setenv("BELEGWERK_DATA", str(folder))
    # Prevent implicit access to the caller's live Zotero database.
    monkeypatch.setenv("BW_ZOTERO_SQLITE", "")
    return folder


@pytest.fixture
def fixture_store(tmp_path: Path) -> FixtureStore:
    return create_fixture_store(tmp_path / "store")
