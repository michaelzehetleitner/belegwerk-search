"""Contract F: the person's profile, read with invented values only."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import belegwerk_search._env as env_module
import belegwerk_search.index as index_module
from belegwerk_search import open_index, read_user_profile
from belegwerk_search import retrieval as retrieval_module
from belegwerk_search._env import load_openai_api_key
from belegwerk_search.cli import run
from belegwerk_search.index import PROFILE_ID, V4_PROFILE_ID

from .fixture_store import FixtureStore
from .test_embedding import FakeProvider
from .test_metadata import _create_zotero_copy

STORE_ID = "synthetic-contract-a"


def _write_profile(data: Path, text: str) -> None:
    (data / "profile.toml").write_text(text, encoding="utf-8")


def _library_profile(store: FixtureStore, extra: str = "") -> str:
    return (
        f'[paths]\nstores = "{store.root.parent}"\nindexes = "indexes"\n'
        f'[library]\nstore = "{store.root.name}"\n{extra}'
    )


def _last_json(text: str) -> dict:
    return json.loads(text.splitlines()[-1])


def test_without_profile_generic_defaults_hold(isolated_data_folder: Path) -> None:
    (isolated_data_folder / "profile.toml").unlink()
    settings = read_user_profile()
    assert settings.data_folder == isolated_data_folder
    assert settings.stores == isolated_data_folder / "library/stores"
    assert settings.indexes == isolated_data_folder / "library/indexes"
    assert settings.store is None and settings.store_root is None
    assert settings.zotero_sqlite is None and settings.index_profile is None
    assert (settings.metadata_source, settings.embeddings) == ("zotero", "off")
    assert settings.domain == "research"


def test_data_folder_default_is_under_home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("BELEGWERK_DATA")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert read_user_profile().data_folder == tmp_path / "Belegwerk-Daten"


def test_paths_resolve_against_data_and_home_unknown_keys_ignored(
    isolated_data_folder: Path, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _write_profile(
        isolated_data_folder,
        '[person]\nname = "Erika Beispiel"\n'
        f'[paths]\nstores = "elsewhere/stores"\nindexes = "{tmp_path}/abs"\n'
        'future_key = 1\n[library]\nstore = "bibliothek"\n'
        'zotero_sqlite = "~/Zettel/zotero.sqlite"\nindex_profile = "aktuell"\n'
        'metadata_source = "none"\n[features]\nembeddings = "openai"\n[later]\nx = 1\n',
    )
    settings = read_user_profile()
    assert settings.store_root == isolated_data_folder / "elsewhere/stores/bibliothek"
    assert settings.indexes == tmp_path / "abs"
    assert settings.zotero_sqlite == tmp_path / "home/Zettel/zotero.sqlite"
    assert settings.index_profile == "aktuell"
    assert (settings.metadata_source, settings.embeddings) == ("none", "openai")


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ('[features]\nembeddings = "local"\n', "features.embeddings"),
        ("[library]\nmetadata_source = 3\n", "library.metadata_source"),
        ('[domain]\nvariant = "law"\n', "domain.variant"),
        ("[library\n", "profile.toml"),
    ],
)
def test_malformed_profile_refuses_naming_the_key(
    isolated_data_folder: Path, text: str, key: str
) -> None:
    _write_profile(isolated_data_folder, text)
    with pytest.raises(ValueError, match=key):
        read_user_profile()
    with pytest.raises(ValueError, match=key):
        run(["status"])


def test_missing_store_refuses_naming_the_key() -> None:
    with pytest.raises(ValueError, match="library.store"):
        run(["build"])
    with pytest.raises(ValueError, match="library.store"):
        run(["status"])


def test_flag_beats_environment_beats_profile(
    fixture_store: FixtureStore,
    isolated_data_folder: Path,
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    zotero = tmp_path / "zotero-copy.sqlite"
    _create_zotero_copy(zotero)
    _write_profile(
        isolated_data_folder,
        _library_profile(fixture_store, f'zotero_sqlite = "{zotero}"\n'),
    )
    monkeypatch.delenv("BW_ZOTERO_SQLITE", raising=False)
    assert run(["build"]) == 0  # store, index root and Zotero copy from the profile
    assert _last_json(capsys.readouterr().out)["metadata_filled"] >= 1
    built = isolated_data_folder / "indexes" / STORE_ID / PROFILE_ID
    assert (built / "index.sqlite").is_file()

    flagged = tmp_path / "flag-index"
    monkeypatch.setenv("BW_ZOTERO_SQLITE", "")  # environment beats profile: no source
    assert run(["build", "--index", str(flagged)]) == 2
    assert "library.zotero_sqlite" in capsys.readouterr().err
    flags = ["--index", str(flagged), "--zotero-sqlite", str(zotero)]
    assert run(["build", *flags]) == 0  # flag beats environment
    assert (flagged / STORE_ID / PROFILE_ID / "index.sqlite").is_file()

    capsys.readouterr()
    assert run(["query", "evidence synthesis", "--mode", "lexical", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["hits"]


def test_index_profile_names_a_link_under_the_index_root(
    fixture_store: FixtureStore, isolated_data_folder: Path, capsys
) -> None:
    _write_profile(
        isolated_data_folder,
        _library_profile(
            fixture_store, 'index_profile = "aktuell"\nmetadata_source = "none"\n'
        ),
    )
    store_dir = isolated_data_folder / "indexes" / STORE_ID
    with pytest.raises(ValueError, match="library.index_profile"):
        run(["build"])  # no link yet: which profile is unknown, so nothing is built
    assert not store_dir.exists()

    assert run(["build", "--profile", "v4", "--no-embed"]) == 0
    (store_dir / "aktuell").symlink_to(V4_PROFILE_ID)
    doc_id = fixture_store.documents["plain"]
    for command in (["build", "--no-embed"], ["remove", "--doc", doc_id]):
        assert run(command) == 0  # through the link, into the v4 index
    capsys.readouterr()
    assert run(["add", "--doc", doc_id, "--no-embed"]) == 0
    assert _last_json(capsys.readouterr().out)["chunks_written"] > 0
    assert sorted(path.name for path in store_dir.iterdir()) == [
        "aktuell",
        V4_PROFILE_ID,
    ]  # no legacy index beside it
    assert run(["status", "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["profile"] == V4_PROFILE_ID
    assert sum(status["documents"].values()) == len(fixture_store.documents)
    assert run(["query", "evidence synthesis", "--mode", "lexical", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["hits"]

    (store_dir / "aktuell").unlink()
    for command in (["add", "--doc", doc_id, "--no-embed"], ["status"]):
        with pytest.raises(ValueError, match="library.index_profile in"):
            run(command)
    assert [path.name for path in store_dir.iterdir()] == [V4_PROFILE_ID]


def test_add_without_index_profile_refuses_instead_of_a_new_legacy_index(
    fixture_store: FixtureStore, isolated_data_folder: Path
) -> None:
    _write_profile(
        isolated_data_folder,
        _library_profile(fixture_store, 'metadata_source = "none"\n'),
    )
    doc_id = fixture_store.documents["plain"]
    for command in (["add", "--doc", doc_id], ["remove", "--doc", doc_id]):
        with pytest.raises(ValueError, match="default: no library.index_profile"):
            run(command)
    with pytest.raises(ValueError, match="'current' \\(--profile\\)"):
        run(["add", "--doc", doc_id, "--profile", "current"])
    assert not (isolated_data_folder / "indexes").exists()


def test_add_embeds_only_when_asked_with_a_ceiling(
    fixture_store: FixtureStore, isolated_data_folder: Path, monkeypatch, capsys
) -> None:
    real_embed = index_module.embed_index
    monkeypatch.setattr(
        index_module,
        "embed_index",
        lambda *args, **kwargs: real_embed(*args, provider=FakeProvider(), **kwargs),
    )
    _write_profile(
        isolated_data_folder,
        _library_profile(
            fixture_store, 'index_profile = "current"\nmetadata_source = "none"\n'
        )
        + '[features]\nembeddings = "openai"\n[domain]\nvariant = "legal"\n',
    )
    assert run(["build", "--profile", "v4", "--no-embed"]) == 0
    store_dir = isolated_data_folder / "indexes" / STORE_ID
    (legal,) = (path.name for path in store_dir.iterdir())
    (store_dir / "current").symlink_to(legal)
    doc_id = fixture_store.documents["plain"]
    for command in (["build"], ["add", "--doc", doc_id]):
        with pytest.raises(ValueError, match="requires --no-embed or --embed"):
            run(command)  # "openai" allows spend; it does not imply it
    with pytest.raises(ValueError, match="--max-spend-eur"):
        run(["add", "--doc", doc_id, "--embed"])
    capsys.readouterr()
    assert run(["add", "--doc", doc_id, "--embed", "--max-spend-eur", "1"]) == 0
    report = _last_json(capsys.readouterr().out)
    assert report["vectors_written"] > 0 and report["spend_eur"] > 0
    assert sorted(path.name for path in store_dir.iterdir()) == ["current", legal]


def test_embeddings_off_refuses_embed_and_states_lexical_only(
    fixture_store: FixtureStore, isolated_data_folder: Path, monkeypatch, capsys
) -> None:
    def no_provider() -> None:
        raise AssertionError("embeddings are off; no provider may be called")

    monkeypatch.setattr(retrieval_module, "_OpenAIEmbedder", no_provider)
    _write_profile(
        isolated_data_folder,
        _library_profile(fixture_store, 'metadata_source = "none"\n'),
    )  # no [features]: embeddings are off by default
    with pytest.raises(ValueError, match='features.embeddings = "off"'):
        run(["build", "--profile", "v4", "--embed", "--max-spend-eur", "1"])
    assert run(["build"]) == 0  # the fixture's legacy vectors are imported, unused
    capsys.readouterr()

    assert run(["query", "evidence synthesis", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "lexical" and payload["hits"]
    assert "lexical only" in payload["note"]
    assert run(["query", "evidence synthesis", "--mode", "semantic"]) == 0
    assert "lexical only" in capsys.readouterr().out
    assert run(["status", "--json"]) == 0
    assert "lexical only" in json.loads(capsys.readouterr().out)["retrieval"]

    index = open_index(isolated_data_folder / "indexes" / STORE_ID / PROFILE_ID)
    assert index.search("evidence synthesis", mode="semantic")
    assert index._last_query_metrics.mode == "lexical"


def test_metadata_none_builds_without_zotero(
    fixture_store: FixtureStore, isolated_data_folder: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setenv("HOME", str(isolated_data_folder))  # no ~/Zotero to fall to
    _write_profile(
        isolated_data_folder,
        _library_profile(fixture_store, 'metadata_source = "none"\n'),
    )
    assert run(["build"]) == 0
    assert _last_json(capsys.readouterr().out)["metadata_missing"] >= 1
    index = open_index(isolated_data_folder / "indexes" / STORE_ID / PROFILE_ID)
    assert index.document(fixture_store.documents["plain"]).title is None


def test_openai_key_from_environment_then_credentials_then_checkout(
    isolated_data_folder: Path, monkeypatch, tmp_path: Path, capsys
) -> None:
    module_file = tmp_path / "checkout" / "src" / "belegwerk_search" / "_env.py"
    module_file.parent.mkdir(parents=True)
    monkeypatch.setattr(env_module, "__file__", str(module_file))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(FileNotFoundError, match="OPENAI_API_KEY"):
        load_openai_api_key()

    (tmp_path / "checkout" / ".env").write_text("OPENAI_API_KEY=alt\n")
    load_openai_api_key()
    assert os.environ["OPENAI_API_KEY"] == "alt"
    assert "deprecated" in capsys.readouterr().err

    monkeypatch.delenv("OPENAI_API_KEY")
    credentials = isolated_data_folder / "credentials"
    credentials.mkdir()
    (credentials / "openai.env").write_text("OPENAI_API_KEY='erfunden'\n")
    load_openai_api_key()
    assert os.environ["OPENAI_API_KEY"] == "erfunden"
    assert capsys.readouterr().err == ""

    monkeypatch.setenv("OPENAI_API_KEY", "aus-der-umgebung")
    load_openai_api_key()
    assert os.environ["OPENAI_API_KEY"] == "aus-der-umgebung"
