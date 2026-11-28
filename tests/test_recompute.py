import json

from tokbench import recompute
from tokbench.adapters import Tokenizer
from tokbench.bench import slug
from tokbench.metrics import raw, summarize


def test_a_published_row_matches_its_counts_and_a_tampered_one_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(recompute, "COUNTS_DIR", tmp_path)
    tok = Tokenizer("chars", 256, lambda t: list(t.encode()), lambda ids: bytes(ids).decode())
    texts, code = {"uk": ["аб в"], "en": ["ab c"]}, ["x = 1\n"]
    measured = raw(tok, texts, code)
    (tmp_path / f"{slug('chars')}.json").write_text(json.dumps(measured))
    row = summarize(measured, texts, code)
    assert recompute.mismatches({"chars": row}, texts, code) == []
    tampered = row | {"uk_over_en": row["uk_over_en"] * 0.9}
    assert recompute.mismatches({"chars": tampered}, texts, code) == [
        f"chars: uk_over_en is {tampered['uk_over_en']}, recomputed {row['uk_over_en']}"
    ]
