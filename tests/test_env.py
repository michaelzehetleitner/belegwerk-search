import os
from pathlib import Path

import belegwerk_search._env as env_module
from belegwerk_search._env import load_openai_api_key


def test_local_env_parser_loads_only_openai_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("IGNORED=value\nOPENAI_API_KEY='secret value'\n", encoding="utf-8")

    load_openai_api_key(env)

    assert os.environ["OPENAI_API_KEY"] == "secret value"


def test_existing_openai_key_wins_without_reading_file(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "already-set")
    load_openai_api_key(tmp_path / "missing.env")
    assert os.environ["OPENAI_API_KEY"] == "already-set"


def test_default_env_path_is_repo_relative_not_cwd(tmp_path: Path, monkeypatch) -> None:
    module_file = tmp_path / "repo" / "src" / "belegwerk_search" / "_env.py"
    module_file.parent.mkdir(parents=True)
    (tmp_path / "repo" / ".env").write_text(
        "OPENAI_API_KEY=repo-secret\n", encoding="utf-8"
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(env_module, "__file__", str(module_file))
    monkeypatch.chdir(elsewhere)

    load_openai_api_key()

    assert os.environ["OPENAI_API_KEY"] == "repo-secret"
