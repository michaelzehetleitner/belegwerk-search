#!/usr/bin/env python3
"""Check public source and Git history without displaying private matches.

Copyright 2026 Michael Zehetleitner. SPDX-License-Identifier: AGPL-3.0-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

IGNORED_DIRECTORIES = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
PRIVATE_ROOTS = {
    "data",
    "var",
    "stores",
    "indexes",
    "notes",
    "chains",
    "tmp",
    "output",
    "credentials",
    "research",
    "prototype",
}
SECRET_PATTERN = re.compile(
    rb"(?<![A-Za-z0-9])(?:sk-(?:proj-)?[A-Za-z0-9_-]{24,}|"
    rb"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)
HOME_PATTERN = re.compile(rb"/(?:Users|home)/[A-Za-z0-9_.-]+(?:/|\b)")
APPROVED_AUTHOR = "Michael Zehetleitner"
# Exact published PDF.js 4.8.69 bytes, independently compared before this exception.
# Upstream strings may coincide with a user's name/home; modified bytes fail review.
UPSTREAM_PDFJS = {
    "src/beleg_viewer/static/vendor/pdfjs/pdf.min.mjs": (
        "85d678eca696a50ed3e372afb4e4831d9cd16c3d56b9b14011b0d982f8e6bcc2"
    ),
    "src/beleg_viewer/static/vendor/pdfjs/pdf.worker.min.mjs": (
        "8806d6a3b155fca69eb4b590629f760794fe3e21e82df102a39762d60eed53e1"
    ),
}
REVIEWED_DEMO = "ce4cb7a8f5ca4ee3fd7e27cc50abc1a09bc67e24ecdfca8367b83c1998650de3"


def run_git(repo: Path, *arguments: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(repo), *arguments], stderr=subprocess.DEVNULL
    )


def read_private_patterns(data: Path) -> list[tuple[str, bytes]]:
    profile_file = data / "profile.toml"
    if not profile_file.is_file():
        raise ValueError(
            "An external profile.toml is required; use --data or BELEGWERK_DATA."
        )
    with profile_file.open("rb") as source:
        profile = tomllib.load(source)
    patterns: list[tuple[str, bytes]] = []
    person = profile.get("person", {})
    if any(
        not isinstance(person.get(key), str) or not person[key].strip()
        for key in ("name", "email")
    ):
        raise ValueError(
            "The external profile must declare the owner's name and email."
        )
    for key in ("name", "email"):
        value = person.get(key)
        if isinstance(value, str) and value.strip():
            patterns.append(("profile-person-" + key, value.encode()))
    for key in ("account", "host", "remote_root", "grobid_src", "sandwich_archive"):
        value = profile.get("grobid", {}).get("lrz", {}).get(key)
        if isinstance(value, str) and value.strip():
            patterns.append(("profile-grobid-" + key, value.encode()))
    home = str(Path.home())
    if home not in ("/", "."):
        patterns.append(("personal-home", home.encode()))
    stores = Path(profile.get("paths", {}).get("stores", "library/stores")).expanduser()
    if not stores.is_absolute():
        stores = data / stores
    roots = [stores / "documents"]
    if stores.is_dir():
        roots.extend(p / "documents" for p in stores.iterdir() if p.is_dir())
    for documents in roots:
        if documents.is_dir():
            for document in documents.iterdir():
                if re.fullmatch(r"zot_[0-9a-f]{16}", document.name):
                    patterns.append(("private-library-id", document.name.encode()))
    return list(dict.fromkeys(patterns))


def is_approved_author_line(line: bytes) -> bool:
    text = line.decode("utf-8", "replace")
    return APPROVED_AUTHOR in text and bool(
        re.search(r"(?:copyright|\bauthor(?:s)?\b|\bname\s*=)", text, re.IGNORECASE)
    )


def check_bytes(
    path: str, content: bytes, patterns: list[tuple[str, bytes]]
) -> list[tuple[str, int]]:
    findings: list[tuple[str, int]] = []
    expected = UPSTREAM_PDFJS.get(path)
    verified_upstream = (
        expected is not None and hashlib.sha256(content).hexdigest() == expected
    )
    reviewed_demo = (
        path == "demo/academic-example.pdf"
        and hashlib.sha256(content).hexdigest() == REVIEWED_DEMO
    )
    if path == "demo/academic-example.pdf" and not reviewed_demo:
        findings.append(("modified-demo-requires-review", 0))
    if expected is not None and not verified_upstream:
        findings.append(("modified-vendored-asset-requires-review", 0))
    private_ids = {
        value for category, value in patterns if category == "private-library-id"
    }
    private_values = [
        (category, value)
        for category, value in patterns
        if category != "private-library-id"
    ]
    for number, line in enumerate(content.splitlines(), 1):
        if SECRET_PATTERN.search(line):
            findings.append(("credential-like-literal", number))
        if HOME_PATTERN.search(line):
            findings.append(("absolute-personal-home", number))
        if private_ids.intersection(re.findall(rb"zot_[0-9a-f]{16}", line)):
            findings.append(("private-library-id", number))
        for category, value in private_values:
            if value in line:
                # Only coincidental short-name bytes in this visibly reviewed PDF.
                if (
                    reviewed_demo
                    and category == "profile-person-name"
                    and len(value) <= 3
                ):
                    continue
                if (
                    category == "profile-person-name"
                    and value.decode("utf-8", "replace") == APPROVED_AUTHOR
                    and is_approved_author_line(line)
                ):
                    continue
                findings.append((category, number))
    if verified_upstream:
        findings = [
            finding
            for finding in findings
            if finding[0]
            not in {"absolute-personal-home", "personal-home", "profile-person-name"}
        ]
    return list(dict.fromkeys(findings))


def check_path(path: str) -> list[tuple[str, int]]:
    parts = Path(path).parts
    name = Path(path).name
    if not parts or Path(path).is_absolute() or ".." in parts:
        return [("unsafe-path", 0)]
    if parts[0] in PRIVATE_ROOTS or name in {"AGENTS.md", "CLAUDE.md"}:
        return [("private-material-path", 0)]
    if (
        name == ".env"
        or name.startswith(".env.")
        or Path(path).suffix.lower() in {".sqlite", ".db", ".pem", ".key", ".p12"}
    ):
        return [("data-or-credential-path", 0)]
    if Path(path).suffix.lower() == ".sql" and path != "system/door/schema.sql":
        return [("database-dump-path", 0)]
    if Path(path).suffix.lower() == ".pdf" and path != "demo/academic-example.pdf":
        return [("unapproved-pdf-path", 0)]
    return []


def get_working_files(repo: Path) -> list[str]:
    try:
        if (
            Path(
                os.fsdecode(run_git(repo, "rev-parse", "--show-toplevel")).strip()
            ).resolve()
            != repo
        ):
            raise ValueError(
                "Use a copy-local repository, not the parent workspace history."
            )
        paths = run_git(
            repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard"
        ).split(b"\0")
        return [os.fsdecode(path) for path in paths if path]
    except (subprocess.CalledProcessError, ValueError):
        return [
            str(p.relative_to(repo))
            for p in repo.rglob("*")
            if (p.is_file() or p.is_symlink())
            and not any(
                part in IGNORED_DIRECTORIES for part in p.relative_to(repo).parts
            )
        ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(
            os.environ.get("BELEGWERK_DATA", "~/Belegwerk-Daten")
        ).expanduser(),
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="Also check every reachable commit and blob before a push.",
    )
    args = parser.parse_args()
    start = time.monotonic()
    repo = Path(__file__).resolve().parents[1]
    try:
        data = args.data.expanduser().resolve()
        if data.is_relative_to(repo):
            raise ValueError(
                "The private-data folder must be outside the application checkout."
            )
        patterns = read_private_patterns(data)
    except (ValueError, OSError, tomllib.TOMLDecodeError):
        print(
            "FAILED: supply an external data folder with a valid profile.toml; "
            "no private values were displayed.",
            file=sys.stderr,
        )
        return 2
    findings: list[tuple[str, str, int]] = []
    checked = 0
    byte_count = 0
    for relative in get_working_files(repo):
        path = repo / relative
        findings.extend(
            (relative, "filename-" + category, 0)
            for category, _ in check_bytes("", os.fsencode(relative), patterns)
        )
        findings.extend(
            (relative, category, line) for category, line in check_path(relative)
        )
        if path.is_symlink():
            findings.append((relative, "symlink-requires-review", 0))
            continue
        if not path.is_file():
            continue
        try:
            content = path.read_bytes()
        except OSError:
            findings.append((relative, "unreadable-file", 0))
            continue
        checked += 1
        byte_count += len(content)
        findings.extend(
            (relative, category, line)
            for category, line in check_bytes(relative, content, patterns)
        )
    commits = 0
    if args.history:
        try:
            if (
                Path(
                    os.fsdecode(run_git(repo, "rev-parse", "--show-toplevel")).strip()
                ).resolve()
                != repo
            ):
                raise subprocess.CalledProcessError(1, ["git", "rev-parse"])
            commit_ids = run_git(repo, "rev-list", "--all").splitlines()
            seen: set[tuple[bytes, str]] = set()
            for commit in commit_ids:
                commits += 1
                metadata = run_git(
                    repo,
                    "show",
                    "-s",
                    "--format=%an%n%ae%n%cn%n%ce",
                    commit.decode(),
                )
                for index, field in enumerate(metadata.splitlines()):
                    field_patterns = patterns
                    if (
                        index in (0, 2)
                        and field.decode("utf-8", "replace") == APPROVED_AUTHOR
                    ):
                        field_patterns = [
                            p for p in patterns if p[0] != "profile-person-name"
                        ]
                    findings.extend(
                        ("[commit metadata]", category, index + 1)
                        for category, _ in check_bytes("", field, field_patterns)
                    )
                message = run_git(repo, "show", "-s", "--format=%B", commit.decode())
                findings.extend(
                    ("[commit message]", category, line)
                    for category, line in check_bytes("", message, patterns)
                )
                for entry in run_git(repo, "ls-tree", "-rz", commit.decode()).split(
                    b"\0"
                ):
                    if not entry:
                        continue
                    header, raw_path = entry.split(b"\t", 1)
                    mode, kind, object_id = header.split()
                    relative = os.fsdecode(raw_path)
                    findings.extend(
                        (relative, "history-filename-" + category, 0)
                        for category, _ in check_bytes("", raw_path, patterns)
                    )
                    findings.extend(
                        (relative, category, line)
                        for category, line in check_path(relative)
                    )
                    if mode == b"120000":
                        findings.append((relative, "historical-symlink", 0))
                    if kind != b"blob" or (object_id, relative) in seen:
                        continue
                    seen.add((object_id, relative))
                    content = run_git(repo, "cat-file", "blob", object_id.decode())
                    checked += 1
                    byte_count += len(content)
                    findings.extend(
                        (relative, "history-" + category, line)
                        for category, line in check_bytes(relative, content, patterns)
                    )
            for entry in run_git(
                repo,
                "for-each-ref",
                "--format=%(objecttype) %(objectname)",
                "refs/tags",
            ).splitlines():
                kind, object_id = entry.split()
                if kind != b"tag":
                    continue
                annotation = run_git(repo, "cat-file", "tag", object_id.decode())
                for number, line in enumerate(annotation.splitlines(), 1):
                    tag_patterns = patterns
                    if line.startswith(("tagger " + APPROVED_AUTHOR + " <").encode()):
                        tag_patterns = [
                            p for p in patterns if p[0] != "profile-person-name"
                        ]
                    findings.extend(
                        ("[annotated tag]", category, number)
                        for category, _ in check_bytes("", line, tag_patterns)
                    )
        except subprocess.CalledProcessError:
            print("FAILED: Git history could not be read.", file=sys.stderr)
            return 2
    unique = sorted(set(findings))
    for relative, category, line in unique:
        label = os.fsencode(relative)
        for _, value in patterns:
            label = label.replace(value, b"[private-value]")
        label = SECRET_PATTERN.sub(b"[credential-like-value]", label)
        label = HOME_PATTERN.sub(b"[private-home]", label)
        print(f"{json.dumps(os.fsdecode(label))}:{line}: {category}")
    print(
        f"{'FAILED' if unique else 'PASSED'}: {checked} files/blobs, "
        f"{byte_count} bytes, {commits} commits, {len(unique)} findings; "
        f"{time.monotonic() - start:.3f}s; paid processing 0."
    )
    return 1 if unique else 0


if __name__ == "__main__":
    raise SystemExit(main())
