import argparse
import io
import json
from collections.abc import Sequence
from pathlib import Path

from tokbench.adapters import Tokenizer
from tokbench.data import DATA_DIR, code_files, flores, sample_text
from tokbench.metrics import round_trip, tokens_per_word

# Common Ukrainian function words forced into the vocabulary: a tempting shortcut, and pitfall one.
FORCED = ["що", "як", "але", "або", "для", "від", "та", "на", "до", "це"]
CLEAN = {
    "model_type": "bpe",
    "vocab_size": 8000,
    "character_coverage": 0.9995,
    "byte_fallback": True,
    "split_digits": True,
    "normalization_rule_name": "identity",
    "remove_extra_whitespaces": False,
    "allow_whitespace_only_pieces": True,
    "add_dummy_prefix": False,
}
CONFIGS = {
    "clean": {},
    "forced pieces": {"user_defined_symbols": FORCED},
    "collapse whitespace": {"remove_extra_whitespaces": True},
    "NFKC": {"normalization_rule_name": "nfkc"},
    "all three": {"user_defined_symbols": FORCED, "remove_extra_whitespaces": True, "normalization_rule_name": "nfkc"},
}
EXAMPLES = ["далеко", "стаття", "нація", "площа 25 м²", "    return x"]


def train(text: str, overrides: dict) -> Tokenizer:
    """A SentencePiece vocabulary trained in memory on text, with the clean settings plus overrides."""
    import sentencepiece as spm

    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(text.splitlines(keepends=True)),
        model_writer=model,
        max_sentence_length=20_000,
        minloglevel=2,
        **(CLEAN | overrides),
    )
    sp = spm.SentencePieceProcessor(model_proto=model.getvalue())
    return Tokenizer("toy", sp.get_piece_size(), sp.encode, sp.decode), sp


def run(text: str) -> dict:
    """Train every configuration and measure what each pitfall costs."""
    uk, en, code = flores("uk"), flores("en"), code_files()
    results = {}
    for name, overrides in CONFIGS.items():
        tok, sp = train(text, overrides)
        results[name] = {
            "tokens_per_word_uk": tokens_per_word(tok, uk),
            "tokens_per_word_en": tokens_per_word(tok, en),
            "round_trip_text": round_trip(tok, uk + en),
            "round_trip_code": round_trip(tok, code),
            "examples": {e: {"pieces": sp.encode(e, out_type=str), "back": sp.decode(sp.encode(e))} for e in EXAMPLES},
        }
    return results


def fetch(mb_per_language: int = 8) -> None:
    """data/sample.txt: the start of FineWeb-2 Ukrainian and FineWeb-Edu English, plus standard-library code
    that is not in the evaluation set."""
    from datasets import load_dataset

    sources = {
        "uk": ("HuggingFaceFW/fineweb-2", "ukr_Cyrl", "test"),
        "en": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train"),
    }
    parts = []
    for name, config, split in sources.values():
        total = 0
        for row in load_dataset(name, config, split=split, streaming=True):
            parts.append(row["text"].strip() + "\n\n")
            total += len(parts[-1].encode("utf-8"))
            if total >= mb_per_language * 1_000_000:
                break
    evaluation = set(code_files())
    parts += [c for c in code_files(n=10_000) if c not in evaluation][:600]
    DATA_DIR.mkdir(exist_ok=True)
    (DATA_DIR / "sample.txt").write_text("".join(parts), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tokbench.pitfalls", description="Train toy vocabularies.")
    parser.add_argument("--fetch", action="store_true", help="download the training sample first")
    args = parser.parse_args(argv)
    if args.fetch:
        fetch()
    results = run(sample_text())
    Path("results").mkdir(exist_ok=True)
    Path("results/pitfalls.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    for name, r in results.items():
        print(
            f"{name:20} uk {r['tokens_per_word_uk']:.2f}  text {r['round_trip_text']:.3f}  code {r['round_trip_code']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
