"""Report core, build-package and per-module Python line budgets.

Tests are excluded. Exit non-zero when a configured budget is exceeded."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "belegwerk_search"
CEILINGS = {"core": 5_700, "build": 1_200}
PER_FILE = 700


def count(paths: list[Path]) -> int:
    return sum(len(p.read_text(encoding="utf-8").splitlines()) for p in paths)


def main() -> int:
    build = sorted((ROOT / "build").rglob("*.py"))
    core = sorted(p for p in ROOT.rglob("*.py") if p not in build)
    totals = {"core": count(core), "build": count(build)}
    status = 0
    for key, lines in totals.items():
        over = lines > CEILINGS[key]
        status |= over
        print(f"{key:5s} {lines:5d} / {CEILINGS[key]:5d} {'OVER' if over else 'ok'}")
    print()
    width = max(len(str(path.relative_to(ROOT))) for path in core + build)
    for path in sorted(core + build, key=lambda p: -count([p])):
        lines = count([path])
        over = lines > PER_FILE
        status |= over
        name = str(path.relative_to(ROOT))
        print(f"{name:{width}s} {lines:5d} / {PER_FILE:5d} {'OVER' if over else 'ok'}")
    return int(status)


if __name__ == "__main__":
    raise SystemExit(main())
