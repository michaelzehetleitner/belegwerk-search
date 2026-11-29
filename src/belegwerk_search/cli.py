"""Command-line interface for index construction and standalone search."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .api import open_index
from .build.cut_adapter import cut_paper, preview
from .index import (
    PROFILE_ID,
    PROFILES,
    BuildInterrupted,
    build_index,
    remove_from_index,
    requantize_index,
    resolve_profile,
    status_data,
)
from .metadata import import_zotero_metadata
from .store import StoreError, locate_paper, open_store, read_paper
from .user_profile import UserProfile, read_user_profile

_STORE_HELP = "Contract-A store root; default paths.stores/library.store of the profile"
_INDEX_HELP = "Contract-B index root; default paths.indexes of the profile"
_PROFILE_HELP = f"default library.index_profile (may be a link), else {PROFILE_ID}"
_LEXICAL_ONLY = 'lexical only: features.embeddings = "off"'


def _common_build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--store", help=_STORE_HELP)
    parser.add_argument("--index", help=_INDEX_HELP)
    parser.add_argument("--profile", help=_PROFILE_HELP)


def _zotero_sqlite(flag: str | None, settings: UserProfile) -> str | None:
    """Flag > $BW_ZOTERO_SQLITE ("" = none) > library.zotero_sqlite > ~/Zotero."""
    if flag or settings.metadata_source != "zotero":
        return flag
    configured = os.environ.get("BW_ZOTERO_SQLITE")
    if configured is not None:
        return configured or None
    if settings.zotero_sqlite is not None:
        return str(settings.zotero_sqlite)
    default = Path.home() / "Zotero" / "zotero.sqlite"
    return str(default) if default.is_file() else None


def _common_index_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--index", help=f"index root or profile directory; {_INDEX_HELP}"
    )
    parser.add_argument("--store", help=f"used to resolve an index root; {_STORE_HELP}")
    parser.add_argument("--profile", help=_PROFILE_HELP)


def _apply_user_profile(args: argparse.Namespace, settings: UserProfile) -> None:
    """Fill omitted flags from the profile (Contract F.3.1: flag > env > profile)."""
    if "index" in args and args.index is None:
        args.index = str(settings.indexes)
    if "profile" in args:  # origin: where the name came from, for a refusal to say
        place = f"library.index_profile in {settings.path}"
        origin = place if settings.index_profile else f"default: no {place}"
        args.profile_origin = "--profile" if args.profile else origin
        name = args.profile or settings.index_profile or PROFILE_ID
        args.profile = (
            resolve_profile(name, settings.domain, settings.embeddings)
            if name == "v4"
            else name
        )
    if "store" in args and args.store is None and settings.store_root is not None:
        args.store = str(settings.store_root)
    needs_store = args.command in {"build", "add", "cut-preview"}
    if needs_store and args.store is None:
        raise ValueError(f"no --store given and library.store unset in {settings.path}")
    if args.command not in {"build", "add"}:
        return
    args.zotero_sqlite = _zotero_sqlite(args.zotero_sqlite, settings)
    args.file_metadata = settings.metadata_source == "files" and not args.zotero_sqlite
    if settings.embeddings == "off":
        if args.embed:
            raise ValueError(
                f'--embed refused: features.embeddings = "off" in {settings.path}'
            )
        args.no_embed = True


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bw-search")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build")
    _common_build_arguments(build)
    build.add_argument("--workers", type=int, default=1)
    build.add_argument("--prune", action="store_true")
    build.add_argument("--no-embed", action="store_true")
    build.add_argument("--embed", action="store_true")
    build.add_argument("--max-spend-eur", type=float)
    build.add_argument("--reuse-from")
    build.add_argument(
        "--zotero-sqlite",
        help="zotero.sqlite for title/author metadata (copied first); default "
        "$BW_ZOTERO_SQLITE, else library.zotero_sqlite, else ~/Zotero/zotero.sqlite; "
        'none when library.metadata_source is not "zotero"; exit 2 if absent and needed',
    )
    build.add_argument(
        "--embed-roles",
        default="body,table,figure,formula,footnote,caption",
    )

    add = commands.add_parser("add")
    _common_build_arguments(add)
    add.add_argument("--doc", required=True)
    add.add_argument("--workers", type=int, default=1)
    add.add_argument("--no-embed", action="store_true")
    add.add_argument("--embed", action="store_true")
    add.add_argument("--max-spend-eur", type=float)
    add.add_argument("--zotero-sqlite")

    cut_preview = commands.add_parser("cut-preview")
    cut_preview.add_argument("--store", help=_STORE_HELP)
    cut_preview.add_argument("--doc", required=True)
    cut_preview.add_argument("--cutter", required=True)
    cut_preview.add_argument("--json", action="store_true")

    remove = commands.add_parser("remove")
    _common_build_arguments(remove)
    remove.add_argument("--doc", required=True)

    status = commands.add_parser("status")
    _common_index_arguments(status)
    status.add_argument("--json", action="store_true")
    status.add_argument("--refresh", action="store_true")

    query = commands.add_parser("query")
    _common_index_arguments(query)
    query.add_argument("text")
    query.add_argument(
        "--mode", choices=("lexical", "semantic", "hybrid"), default="hybrid"
    )
    query.add_argument("--limit", type=int, default=20)
    query.add_argument("--doc", action="append", dest="doc_ids")
    query.add_argument("--item-key", action="append", dest="item_keys")
    query.add_argument("--collection")
    query.add_argument("--section")
    query.add_argument("--role", action="append", dest="roles")
    query.add_argument("--all-terms", action="store_true")
    query.add_argument(
        "--also",
        action="append",
        dest="also",
        help="another phrasing of the query for the semantic leg (repeatable); "
        "a chunk stands by its best rank on any phrasing",
    )
    query.add_argument("--explain", action="store_true")
    query.add_argument("--json", action="store_true")

    chunk = commands.add_parser("chunk")
    _common_index_arguments(chunk)
    chunk.add_argument("doc_id")
    chunk.add_argument("chunk_id")

    quote = commands.add_parser("quote")
    _common_index_arguments(quote)
    quote.add_argument("doc_id")
    quote.add_argument("text")

    metadata = commands.add_parser("metadata")
    _common_index_arguments(metadata)
    metadata.add_argument("--zotero-sqlite", required=True)

    requantize = commands.add_parser("requantize")
    requantize.add_argument(
        "--from", dest="source", required=True, help="float32 profile directory"
    )
    requantize.add_argument(
        "--to", dest="destination", required=True, help="new int8 profile directory"
    )
    return parser


def _resolve_index(args: argparse.Namespace) -> tuple[Path, str]:
    """The index --index/--profile name (a link such as `current` is followed), its id.

    `build`/`add` get the root back for an index in its own place, where `build_index`
    finds it; only `build` may name a profile id not built yet. Else refuse (F.3.1).
    """
    supplied = Path(args.index).expanduser().resolve()
    if (supplied / "index.sqlite").is_file():
        return supplied, args.profile
    if not args.store:
        raise ValueError(
            "--store (or library.store in the profile) is required "
            "when --index is an index root"
        )
    store_dir = supplied / open_store(args.store).store_instance_id
    named = store_dir / args.profile
    if (named / "index.sqlite").is_file():
        directory = named.resolve()
        writes = args.command in {"build", "add"}
        in_place = writes and directory.parent == store_dir.resolve()
        return supplied if in_place else directory, directory.name
    if args.command == "build" and args.profile in PROFILES and not named.is_symlink():
        return supplied, args.profile
    raise ValueError(
        f"no index at {named} for profile {args.profile!r} ({args.profile_origin}); "
        "build one with `bw-search build --profile v4 …` or name another with --profile"
    )


def _print_report(report: object) -> None:
    print(json.dumps(asdict(report), sort_keys=True))


def _jsonable(value: object) -> object:
    if hasattr(value, "__dataclass_fields__"):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _run_query(args: argparse.Namespace, *, lexical_only: bool = False) -> int:
    if args.limit < 1:
        raise ValueError("--limit must be at least 1")
    index = open_index(_resolve_index(args)[0])
    try:
        hits = index.search(
            args.text,
            mode=args.mode,
            limit=args.limit,
            doc_ids=args.doc_ids,
            item_keys=args.item_keys,
            collection=args.collection,
            section=args.section,
            roles=tuple(args.roles) if args.roles is not None else None,
            all_terms=args.all_terms,
            # Only when given, so a query without phrasings reads as before.
            **({"also": args.also} if args.also else {}),
        )
        measured = index._last_query_metrics  # set by every search that returns
        metrics: dict[str, Any] = {
            "latency_ms": round(measured.latency_ms, 3),
            "input_tokens": measured.input_tokens,
            "spend_usd": measured.spend_usd,
        }
        rows: list[dict[str, Any]] = []
        for hit in hits:
            row = dict(_jsonable(hit))
            if not args.explain:
                row.pop("lexical_rank", None)
                row.pop("semantic_rank", None)
            rows.append(row)
        metrics["rows"] = len(rows)
        metrics["result_bytes"] = len(
            json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
        )
        note = _LEXICAL_ONLY if lexical_only and args.mode != "lexical" else None
        if args.json:
            payload = {"mode": "lexical" if note else args.mode, "hits": rows}
            print(
                json.dumps(
                    {**payload, **metrics, **({"note": note} if note else {})},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        else:
            for row in rows:
                title = row.get("title") or row["doc_id"]
                pages = ",".join(str(page) for page in row.get("pages", [])) or "-"
                line = (
                    f"{row['rank']:>3} {title} [{row['doc_id']}:{row['chunk_id']}] "
                    f"score={row['score']:.8g} pages={pages}"
                )
                if args.explain:
                    line += (
                        f" lexical_rank={row.get('lexical_rank')}"
                        f" semantic_rank={row.get('semantic_rank')}"
                    )
                print(line)
                print(row.get("snippet", ""))
            if note:
                print(f"{note} (asked for {args.mode})")
            print(
                f"latency_ms={metrics['latency_ms']} "
                f"rows={metrics['rows']} result_bytes={metrics['result_bytes']} "
                f"input_tokens={metrics['input_tokens']} "
                f"spend_usd={metrics['spend_usd']}"
            )
        return 0
    finally:
        index._close()


def _run_lookup(args: argparse.Namespace) -> int:
    index = open_index(_resolve_index(args)[0])
    started = time.perf_counter()
    try:
        if args.command == "chunk":
            value = index.chunk(args.doc_id, args.chunk_id)
        else:
            value = index.find_quote(args.doc_id, args.text)
        payload = {
            "result": _jsonable(value),
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "spend_usd": 0.0,
        }
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        return 0
    finally:
        index._close()


def _run_metadata(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    report = import_zotero_metadata(_resolve_index(args)[0], args.zotero_sqlite)
    payload = dict(_jsonable(report))
    payload.update(
        latency_ms=round((time.perf_counter() - started) * 1000, 3), spend_usd=0.0
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


def _run_cut_preview(args: argparse.Namespace, domain: str) -> int:
    if args.cutter != "v4":
        raise ValueError("phase 1 supports only --cutter v4")
    location = locate_paper(open_store(args.store), args.doc)
    source_pdf = location.directory / "source.pdf"
    paper = read_paper(location, legacy=False)
    payload = preview(paper, cut_paper(paper, source_pdf, domain))
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    else:
        print(
            "CutReceipt "
            + json.dumps(payload["receipt"], ensure_ascii=False, sort_keys=True)
        )
        print(
            "Normalisation "
            + json.dumps(payload["normalisation"], ensure_ascii=False, sort_keys=True)
        )
        for chunk in payload["chunks"]:
            print(
                f"chunk ordinal={chunk['ordinal']} role={chunk['role']} pages={chunk['pages']} "
                f"heading_path={chunk['heading_path']} length={chunk['length']} flags={chunk['flags']}"
            )
            print(chunk.get("override_text", chunk["first_200"]))
    return 0


def run(arguments: list[str] | None = None) -> int:
    args = _parser().parse_args(arguments)
    settings = read_user_profile()
    _apply_user_profile(args, settings)
    if args.command in {"build", "add"}:
        store = open_store(args.store)
        target, profile_id = _resolve_index(args)
    if args.command == "build":
        _, report = build_index(
            store,
            target,
            profile_id,
            workers=args.workers,
            prune=args.prune,
            no_embed=args.no_embed,
            embed=args.embed,
            max_spend_eur=args.max_spend_eur,
            reuse_from=args.reuse_from,
            embed_roles=tuple(
                role.strip() for role in args.embed_roles.split(",") if role.strip()
            ),
            zotero_sqlite=args.zotero_sqlite,
            file_metadata=args.file_metadata,
        )
        _print_report(report)
        if (
            report.metadata_missing
            and args.zotero_sqlite is None
            and settings.metadata_source == "zotero"
        ):
            message = (
                "indexed papers have an item key but no Zotero metadata "
                "(--zotero-sqlite or library.zotero_sqlite)"
            )
            print(f"ERROR: {report.metadata_missing} {message}", file=sys.stderr)
            return 2
        return 0 if report.papers_failed == 0 else 1
    if args.command == "add":
        location = locate_paper(store, args.doc)
        _, report = build_index(
            store,
            target,
            profile_id,
            workers=args.workers,
            force_doc_ids={location.doc_id},
            only_doc_ids={location.doc_id},
            operation="add",
            no_embed=args.no_embed,
            embed=args.embed,
            max_spend_eur=args.max_spend_eur,
            zotero_sqlite=args.zotero_sqlite,
            file_metadata=args.file_metadata,
        )
        _print_report(report)
        return 0 if report.papers_failed == 0 else 1
    if args.command == "remove":
        report = remove_from_index(_resolve_index(args)[0], args.doc)
        _print_report(report)
        return 0
    if args.command == "status":
        status = status_data(_resolve_index(args)[0], refresh=args.refresh)
        if settings.embeddings == "off":
            status["retrieval"] = _LEXICAL_ONLY
        if args.json:
            print(json.dumps(status, ensure_ascii=False, sort_keys=True))
        else:
            for key, value in status.items():
                print(f"{key}: {value}")
        return 0
    if args.command == "query":
        return _run_query(args, lexical_only=settings.embeddings == "off")
    if args.command in {"chunk", "quote"}:
        return _run_lookup(args)
    if args.command == "metadata":
        return _run_metadata(args)
    if args.command == "requantize":
        _print_report(requantize_index(args.source, args.destination))
        return 0
    if args.command == "cut-preview":
        return _run_cut_preview(args, settings.domain)
    raise AssertionError(f"unhandled command: {args.command}")


def main() -> None:
    try:
        raise SystemExit(run())
    except BuildInterrupted as exc:
        print(f"build interrupted: {exc}", file=sys.stderr)
        raise SystemExit(143) from exc
    except (FileNotFoundError, StoreError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
