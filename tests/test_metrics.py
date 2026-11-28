import re

import pytest

from tokbench.adapters import Tokenizer
from tokbench.metrics import chars_per_token, counts, measure, parity, raw, round_trip, summarize, tokens_per_word


def _chars():
    """One token per character: easy to count by hand."""
    return Tokenizer("chars", 256, lambda t: list(t.encode("utf-8")), lambda ids: bytes(ids).decode("utf-8"))


def _lossy():
    """Collapses runs of spaces, like a normaliser that breaks code indentation."""
    return Tokenizer("lossy", 1, lambda t: list(re.sub(" +", " ", t).encode()), lambda ids: bytes(ids).decode())


def test_tokens_per_word_counts_letters_and_digits_as_words():
    assert tokens_per_word(_chars(), ["ab cd", "e"]) == pytest.approx(6 / 3)


def test_chars_per_token():
    assert chars_per_token(_chars(), ["abcd"]) == 1.0
    assert chars_per_token(_chars(), ["її"]) == 0.5  # Cyrillic letters are two bytes each


def test_parity_is_the_ratio_of_totals_with_an_interval():
    ratio, (low, high) = parity(counts(_chars(), ["аб"] * 50), counts(_chars(), ["ab"] * 50))
    assert ratio == pytest.approx(2.0)
    assert low == pytest.approx(2.0) and high == pytest.approx(2.0)


def test_round_trip_detects_lost_whitespace():
    code = ["def f():\n    return 1\n", "x = 1\n"]
    assert round_trip(_chars(), code) == 1.0
    assert round_trip(_lossy(), code) == 0.5


def test_measure_returns_every_field():
    row = measure(_chars(), {"uk": ["аб"], "en": ["ab"]}, ["x = 1\n"])
    assert row["uk_over_en"] == pytest.approx(2.0)
    assert set(row["chars_per_token"]) == {"uk", "en", "code"}
    assert row["round_trip_code"] == 1.0


def test_a_row_can_be_rebuilt_from_its_raw_counts_alone():
    texts, code = {"uk": ["аб в", "г"], "en": ["ab c", "d"]}, ["x = 1\n"]
    measured = raw(_chars(), texts, code)
    assert measured["counts"]["uk"] == [7, 2]  # Cyrillic letters are two bytes
    assert summarize(measured, texts, code) == measure(_chars(), texts, code)
