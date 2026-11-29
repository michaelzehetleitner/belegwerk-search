from __future__ import annotations

import io
import json
import os
import signal
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from belegwerk_search import open_index
from belegwerk_search.build.embedding import _connect
from belegwerk_search.build.ollama import (
    OllamaProvider,
    embed_index_ollama,
    validate_vectors,
)
from belegwerk_search.index import build_index, resolve_profile
from belegwerk_search.ollama import (
    MODEL,
    QUERY_INSTRUCTION,
    validate_url,
)
from belegwerk_search.store import open_store


class FakeOpener:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        if self.error:
            raise self.error
        return io.BytesIO(json.dumps(self.payload).encode())


def test_local_query_uses_real_api_shape_and_never_truncates():
    provider = OllamaProvider("http://127.0.0.1:19844")
    provider.opener = FakeOpener(
        {"embeddings": [[1.0] + [0.0] * 1023], "prompt_eval_count": 8}
    )
    vector, tokens, spend = provider.embed_query("Eine deutsche Frage")
    request, timeout = provider.opener.requests[0]
    body = json.loads(request.data)
    assert request.full_url == "http://127.0.0.1:19844/api/embed"
    assert body["model"] == MODEL
    assert body["input"] == [
        f"Instruct: {QUERY_INSTRUCTION}\nQuery: Eine deutsche Frage"
    ]
    assert body["truncate"] is False
    assert timeout == 30 and tokens == 8 and spend == 0
    assert vector[0] == 1 and len(vector) == 1024
    assert "Authorization" not in request.headers


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:11434",
        "http://example.org:11434",
        "http://127.0.0.1:11434/private",
        "http://user:password@127.0.0.1:11434",
        "http://127.0.0.1:11434?token=example",
    ],
)
def test_provider_refuses_remote_or_credentialled_endpoints(url):
    with pytest.raises(ValueError):
        validate_url(url)


@pytest.mark.parametrize(
    "vector", [[0.0] * 1024, [1.0] * 768, [float("nan")] * 1024, [True] * 1024]
)
def test_provider_refuses_invalid_vectors(vector):
    with pytest.raises(ValueError):
        validate_vectors([vector], 1)


@pytest.mark.parametrize(
    "error,message",
    [
        (urllib.error.URLError("unavailable"), "lexical search remains available"),
        (
            urllib.error.HTTPError("http://127.0.0.1", 404, "missing", {}, None),
            "install the selected model",
        ),
        (
            urllib.error.HTTPError("http://127.0.0.1", 400, "input too long", {}, None),
            "no text was silently truncated",
        ),
    ],
)
def test_local_failure_is_explicit_without_fallback(error, message):
    provider = OllamaProvider()
    provider.opener = FakeOpener(error=error)
    with pytest.raises(ValueError, match=message):
        provider(["invented text"])


class FakeVectors:
    def __init__(self, stop_once=False):
        self.calls = 0
        self.stop_once = stop_once

    def __call__(self, texts):
        self.calls += 1
        if self.stop_once:
            self.stop_once = False
            os.kill(os.getpid(), signal.SIGTERM)
        return [[1.0] + [0.0] * 1023 for _ in texts], 4 * len(texts)


def test_local_index_is_separate_and_resumes_committed_papers(
    fixture_store, tmp_path, isolated_data_folder
):
    (isolated_data_folder / "profile.toml").write_text(
        '[features]\nembeddings = "ollama"\n'
    )
    profile = resolve_profile("v4", embedding_provider="ollama")
    directory, report = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", profile, no_embed=True
    )
    assert "qwen3e" in directory.name and report.vectors_written == 0
    first = embed_index_ollama(
        directory,
        roles=("body", "table"),
        emit=lambda _: None,
        provider=FakeVectors(stop_once=True),
    )
    assert first.interrupted and first.vectors_written > 0
    second = embed_index_ollama(
        directory, roles=("body", "table"), emit=lambda _: None, provider=FakeVectors()
    )
    final_provider = FakeVectors()
    third = embed_index_ollama(
        directory, roles=("body", "table"), emit=lambda _: None, provider=final_provider
    )
    assert (
        not second.interrupted
        and third.vectors_written == 0
        and final_provider.calls == 0
    )
    connection = _connect(directory)
    total = connection.execute("SELECT count(*) FROM vectors").fetchone()[0]
    assert total == first.vectors_written + second.vectors_written
    assert [
        row[0]
        for row in connection.execute(
            "SELECT DISTINCT vector_model FROM chunks WHERE vector_model IS NOT NULL"
        )
    ] == [MODEL]
    tokens = json.loads(
        connection.execute(
            "SELECT value FROM meta WHERE key='local_embedding_input_tokens'"
        ).fetchone()[0]
    )
    assert tokens == total * 4
    connection.close()


def test_query_refuses_model_mismatch_before_openai(
    fixture_store, tmp_path, isolated_data_folder
):
    directory, _ = build_index(
        open_store(fixture_store.root), tmp_path / "indexes", "v4", no_embed=True
    )
    (isolated_data_folder / "profile.toml").write_text(
        '[features]\nembeddings = "ollama"\n'
    )
    index = open_index(directory)
    try:
        with pytest.raises(ValueError, match="matching index"):
            index._embed("invented question")
    finally:
        index._close()


def test_local_mode_refuses_remote_index_build_before_writing(
    fixture_store, tmp_path, isolated_data_folder
):
    (isolated_data_folder / "profile.toml").write_text(
        '[features]\nembeddings = "ollama"\n'
    )
    directory = tmp_path / "indexes"
    with pytest.raises(ValueError, match="matching index"):
        build_index(
            open_store(fixture_store.root), directory, "v4", embed=True, max_spend_eur=1
        )
    assert not directory.exists()


def test_local_provider_never_follows_http_redirects():
    class Redirect(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:1/elsewhere")
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        provider = OllamaProvider(f"http://127.0.0.1:{server.server_port}")
        with pytest.raises(ValueError, match="HTTP 302"):
            provider(["invented demonstration text"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
