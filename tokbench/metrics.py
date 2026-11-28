import random
import re

from tokbench.adapters import Tokenizer

WORD = re.compile(r"\w+")


def counts(tok: Tokenizer, texts: list[str]) -> list[int]:
    return [len(tok.encode(t)) for t in texts]


def tokens_per_word(tok: Tokenizer, sentences: list[str]) -> float:
    """Fertility: tokens over words, where a word is a run of letters or digits."""
    return sum(counts(tok, sentences)) / words(sentences)


def words(sentences: list[str]) -> int:
    return sum(len(WORD.findall(s)) for s in sentences)


def chars_per_token(tok: Tokenizer, texts: list[str]) -> float:
    return sum(map(len, texts)) / sum(counts(tok, texts))


def parity(a: list[int], b: list[int], resamples: int = 2_000, seed: int = 0):
    """How many times more tokens the sentences behind counts a cost than their English originals behind
    counts b (Petrov et al., 2023), with a 95% bootstrap interval over sentence pairs."""
    rng = random.Random(seed)
    n = len(a)
    ratios = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        ratios.append(sum(a[i] for i in idx) / sum(b[i] for i in idx))
    ratios.sort()
    return sum(a) / sum(b), (ratios[int(0.025 * resamples)], ratios[int(0.975 * resamples) - 1])


def round_trip(tok: Tokenizer, texts: list[str]) -> float:
    """Share of texts that come back byte for byte after encode and decode."""
    return sum(survives(tok, texts)) / len(texts)


def survives(tok: Tokenizer, texts: list[str]) -> list[bool]:
    return [tok.decode(tok.encode(t)) == t for t in texts]


def raw(tok: Tokenizer, flores: dict[str, list[str]], code: list[str]) -> dict:
    """Everything measured per sentence and per file. Published, so anyone can recompute every row."""
    return {
        "vocab": tok.vocab,
        "counts": {lang: counts(tok, s) for lang, s in flores.items()} | {"code": counts(tok, code)},
        "round_trip": {"text": survives(tok, flores["uk"] + flores["en"]), "code": survives(tok, code)},
    }


def summarize(measured: dict, flores: dict[str, list[str]], code: list[str]) -> dict:
    """The row of the results table, computed only from raw counts and the public texts."""
    c = measured["counts"]
    ratio, ci = parity(c["uk"], c["en"])
    text_chars = {lang: sum(map(len, s)) for lang, s in flores.items()} | {"code": sum(map(len, code))}
    return {
        "vocab": measured["vocab"],
        "tokens_per_word": {lang: sum(c[lang]) / words(s) for lang, s in flores.items()},
        "chars_per_token": {k: text_chars[k] / sum(c[k]) for k in text_chars},
        "uk_over_en": ratio,
        "uk_over_en_ci": ci,
        "round_trip_text": sum(measured["round_trip"]["text"]) / len(measured["round_trip"]["text"]),
        "round_trip_code": sum(measured["round_trip"]["code"]) / len(measured["round_trip"]["code"]),
    }


def measure(tok: Tokenizer, flores: dict[str, list[str]], code: list[str]) -> dict:
    return summarize(raw(tok, flores, code), flores, code)
