import argparse
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

from tokbench.adapters import PUBLIC, load
from tokbench.data import LANGS, code_files, flores
from tokbench.metrics import raw, summarize

COUNTS_DIR = Path("results/counts")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name: str, measured: dict, row: dict, rows: dict) -> None:
    """Keep the row for the table and write the per-sentence counts behind it."""
    COUNTS_DIR.mkdir(parents=True, exist_ok=True)
    (COUNTS_DIR / f"{slug(name)}.json").write_text(json.dumps(measured))
    rows[name] = row


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tokbench.bench", description="Measure tokenizers.")
    parser.add_argument("--sp", action="append", default=[], metavar="NAME=PATH", help="add a SentencePiece model")
    parser.add_argument("--out", type=Path, default=Path("results/public.json"))
    parser.add_argument("--only-extra", action="store_true", help="skip the public tokenizers")
    args = parser.parse_args(argv)
    texts = {lang: flores(lang) for lang in LANGS}
    code = code_files()
    specs = [] if args.only_extra else [(name, *spec) for name, spec in PUBLIC.items()]
    specs += [(name, "sp", path) for name, path in (item.split("=", 1) for item in args.sp)]
    rows = {}
    for name, kind, source in specs:
        measured = raw(load(name, kind, source), texts, code)
        row = summarize(measured, texts, code)
        if kind == "sp":
            row["sha256"] = sha256(Path(source))  # pins the exact file measured, without publishing it
        save(name, measured, row, rows)
        print(f"{name}: {row['tokens_per_word']['uk']:.2f} tokens per Ukrainian word", flush=True)
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
