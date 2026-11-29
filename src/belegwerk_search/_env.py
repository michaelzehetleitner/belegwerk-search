"""The OpenAI key for live embedding calls (Contract F.2: `<data>/credentials/`)."""

import os
import sys
from pathlib import Path

from .user_profile import find_data_folder


def load_openai_api_key(path: str | Path | None = None) -> None:
    """Environment first, then `<data>/credentials/openai.env`.

    The checkout's own `.env` is still read when the credentials file is absent — the
    resident door relies on it until its profile exists — with a one-line warning.
    """
    if os.environ.get("OPENAI_API_KEY"):
        return
    if path is None:
        path = find_data_folder() / "credentials" / "openai.env"
        legacy = Path(__file__).parents[2] / ".env"
        if not path.is_file() and legacy.is_file():
            print(
                f"warning: OPENAI_API_KEY read from {legacy} (deprecated); "
                f"move it to {path}",
                file=sys.stderr,
            )
            path = legacy
    env_path = Path(path)
    if not env_path.is_file():
        raise FileNotFoundError(
            f"OPENAI_API_KEY is not set and {env_path} does not exist"
        )
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        name, separator, value = raw.strip().partition("=")
        if separator and name == "OPENAI_API_KEY":
            os.environ[name] = value.strip().strip("\"'")
            return
