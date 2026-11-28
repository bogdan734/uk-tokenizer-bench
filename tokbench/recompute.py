import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path

from tokbench.bench import COUNTS_DIR, slug
from tokbench.data import LANGS, code_files, flores
from tokbench.metrics import summarize


def mismatches(results: dict, texts: dict, code: list[str]) -> list[str]:
    """Rebuild every row from its published per-sentence counts and list the fields that differ."""
    problems = []
    for name, row in results.items():
        rebuilt = summarize(json.loads((COUNTS_DIR / f"{slug(name)}.json").read_text()), texts, code)
        for key, value in rebuilt.items():
            if not _close(value, row[key]):
                problems.append(f"{name}: {key} is {row[key]}, recomputed {value}")
    return problems


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=True))
    return math.isclose(a, b, rel_tol=1e-9)


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m tokbench.recompute", description="Check every published row against its raw counts."
    ).parse_args(argv)
    texts, code = {lang: flores(lang) for lang in LANGS}, code_files()
    problems = []
    for path in (Path("results/public.json"), Path("results/kalorad.json")):
        results = json.loads(path.read_text())
        problems += mismatches(results, texts, code)
        print(f"{path}: {len(results)} rows checked")
    print("\n".join(problems) or "every number matches its raw counts")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
