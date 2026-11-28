import pytest

from tokbench.pitfalls import FORCED, train
from tokbench.plot import figure, table

TEXT = (
    "далеко стаття нація площа 25 м² і ще трохи тексту українською мовою для словника\n"
    "def f(x):\n    return x + 1\n\nclass A:\n    def g(self):\n        return 2\n"
) * 200


@pytest.fixture(scope="module")
def clean():
    return train(TEXT, {"vocab_size": 400})


def test_the_clean_settings_round_trip_code_and_symbols(clean):
    tok, _ = clean
    for text in ("    return x + 1\n", "площа 25 м²"):
        assert tok.decode(tok.encode(text)) == text


def test_collapsing_whitespace_breaks_indentation():
    tok, _ = train(TEXT, {"vocab_size": 400, "remove_extra_whitespaces": True})
    assert tok.decode(tok.encode("    return x")) == "return x"


def test_nfkc_rewrites_superscripts():
    tok, _ = train(TEXT, {"vocab_size": 400, "normalization_rule_name": "nfkc"})
    assert tok.decode(tok.encode("м²")) == "м2"


def test_forced_pieces_cut_through_words():
    _, sp = train(TEXT, {"vocab_size": 400, "user_defined_symbols": FORCED})
    assert "але" in sp.encode("далеко", out_type=str)


def _row(uk):
    return {
        "vocab": 1000,
        "tokens_per_word": {"uk": uk, "en": 1.2, "ru": 2.0},
        "uk_over_en": uk / 1.2,
        "uk_over_en_ci": (1.0, 2.0),
        "chars_per_token": {"code": 3.0},
        "round_trip_text": 1.0,
        "round_trip_code": 0.5,
    }


def test_figure_and_table(tmp_path):
    out = tmp_path / "t.png"
    figure({"A": _row(2.4)}, {"B v1": _row(2.1)}, out)
    assert out.read_bytes()[:4] == b"\x89PNG"
    assert "| A | 1,000 | 2.40 / 1.20 / 2.00 | ×2.00 [1.00, 2.00] | 3.00 | 100.0% / 50.0% |" in table({"A": _row(2.4)})
