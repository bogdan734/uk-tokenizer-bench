# uk-tokenizer-bench: what Ukrainian costs in tokens

![Tokens per Ukrainian word, and three ways to break a tokenizer](assets/card.png)

The same sentence costs a model more tokens in Ukrainian than in English, and every extra token is paid for in context length, latency and money. This repository measures that cost for public tokenizers on FLORES-200, checks whether text and code survive a round trip byte for byte, and reproduces three mistakes that break a tokenizer on a small vocabulary trained from open data.

I built the tokenizers of [Kalorad](https://kalorad.app), a Ukrainian-first language model. Its vocabularies are not public, but their statistics are: the second table measures every version with the same code on the same public text.

## Quick start

```bash
pip install -r requirements.txt
python -m tokbench.bench               # public tokenizers -> results/public.json, under a minute on a laptop
python -m tokbench.pitfalls --fetch    # toy vocabularies on open data -> results/pitfalls.json
python -m tokbench.plot                # redraws the chart and prints the tables
python -m tokbench.bench --only-extra --sp "mine=path/to/tokenizer.model" --out results/mine.json
scripts/check                          # ruff and the tests
```

FLORES-200 is downloaded from Meta on first use (CC-BY-SA 4.0). The Hugging Face tokenizers are public; some repositories ask you to accept their terms first.

## Public tokenizers

FLORES-200 devtest: the same 1,012 professionally translated sentences in every language. Code: 300 files of the Python 3.13 standard library.

| Tokenizer | Vocabulary | Tokens per word, uk / en / ru | Ukrainian vs English (95% CI) | Characters per token, code | Round trip, text / code |
|---|---|---|---|---|---|
| GPT-4o (o200k) | 200,019 | 2.42 / 1.21 / 1.93 | ×1.75 [1.73, 1.77] | 3.79 | 100.0% / 100.0% |
| Llama 3.1 | 128,256 | 2.30 / 1.22 / 2.22 | ×1.64 [1.63, 1.66] | 3.84 | 100.0% / 100.0% |
| Qwen3 | 151,669 | 3.56 / 1.24 / 2.45 | ×2.50 [2.47, 2.53] | 3.73 | 100.0% / 100.0% |
| Gemma 3 | 262,145 | 2.25 / 1.22 / 1.87 | ×1.61 [1.59, 1.63] | 3.34 | 100.0% / 100.0% |
| Mistral-Nemo | 131,072 | 2.48 / 1.25 / 2.12 | ×1.73 [1.71, 1.75] | 3.43 | 100.0% / 100.0% |
| Lapa (Ukrainian) | 262,145 | 1.45 / 1.22 / 2.03 | ×1.04 [1.03, 1.05] | 3.34 | 100.0% / 100.0% |
| SmolLM2 (English) | 49,152 | 5.65 / 1.24 / 5.44 | ×3.95 [3.90, 4.00] | 3.32 | 100.0% / 100.0% |

![Tokens per Ukrainian word for every tokenizer](assets/tokens_per_word.png)

- A Ukrainian sentence costs 1.6 to 2.5 times the tokens of its English original in general-purpose tokenizers, and almost 4 times in an English-only one.
- Lapa, a Gemma 3 vocabulary extended for Ukrainian, nearly closes the gap (×1.04) at the price of a 262k vocabulary: in a model 3,840 wide that is a billion parameters of embeddings.
- All of them return text and code byte for byte.

## Kalorad vocabularies, version by version

Measured with the same code. Vocabulary sizes, the vocabulary files, the training code and the training data are not published.

| Version | Tokens per word, uk / en / ru | Ukrainian vs English (95% CI) | Characters per token, code | Round trip, text / code |
|---|---|---|---|---|
| v1 | 2.11 / 1.37 / 2.00 | ×1.34 [1.33, 1.35] | 3.24 | 96.7% / 2.3% |
| v2, small | 1.79 / 1.46 / 1.95 | ×1.07 [1.06, 1.08] | 2.95 | 100.0% / 100.0% |
| v2, medium | 1.68 / 1.38 / 1.83 | ×1.06 [1.05, 1.07] | 3.07 | 100.0% / 100.0% |
| v2, large | 1.61 / 1.34 / 1.74 | ×1.05 [1.04, 1.06] | 3.12 | 100.0% / 100.0% |
| **v3, in the trained models** | 1.78 / 1.41 / 1.79 | ×1.10 [1.09, 1.11] | 3.04 | 100.0% / 100.0% |
| v4, experimental | 1.60 / 1.19 / 1.60 | ×1.17 [1.16, 1.18] | 3.49 | 100.0% / 100.0% |

- **v1 had bugs**, and later versions fixed them: from v2 on, every text and every code file comes back byte for byte, and a Ukrainian sentence costs about as many tokens as its English original.
- **v2** was trained at three sizes to choose one.
- **v3** is the vocabulary of the 1.24B and 8.5B models.
- **v4 and v5 were experiments.** v4 needs the fewest tokens per word in all three languages and on code, yet small models trained on it learned slightly worse from the same text, so v3 stayed. v5 did not beat v3 either and is not measured here.

Fewer tokens per word is not the goal by itself: v4 compresses best and still lost. The tables measure cost; whether a model learns well from a vocabulary takes training runs.

## Check the numbers yourself

[`results/counts/`](results/counts) holds the token count of every FLORES sentence and every code file, and whether each one came back byte for byte, for every tokenizer above, Kalorad's included. The counts cannot rebuild a vocabulary, but every number in both tables can be rebuilt from them:

```bash
python -m tokbench.recompute     # recomputes all 13 rows from the raw counts and the public texts
```

The Kalorad vocabulary files are not published. Their SHA-256 hashes pin exactly which files were measured:

- Kalorad v1: `a08cf53fd16edbad83af3d493b875cb45369199a2f4f272ac9c85c6b1f2e8b13`
- Kalorad v2, small: `6cdf89a902fa491b850db6510678b0c6a95b858d1890919a8fa0279c102a268c`
- Kalorad v2, medium: `3b363b13617afa3065a91e83a16c3a6e9706850213206a2559b09f02d83fc07f`
- Kalorad v2, large: `021f1c6b9114d9d98791e9266e8eafb9f339bed318a7504537a92bebbf100bae`
- Kalorad v3: `53f9fb2e6cacac10d0855c91bbbcec9189e6b29a75a3f63ed8d50e8ded5aac6e`
- Kalorad v4, experimental: `2a92fb61ca503f51ea515a8fa02901e7308711f0d336f866945f016595c6bc8b`

## Three ways to break a tokenizer

[`tokbench/pitfalls.py`](tokbench/pitfalls.py) trains an 8k SentencePiece BPE vocabulary on open data (FineWeb-2 Ukrainian, FineWeb-Edu English, standard-library code outside the test set), once with clean settings and once with each mistake turned on:

| Settings | Tokens per Ukrainian word | Round trip, text | Round trip, code |
|---|---|---|---|
| clean: no forced pieces, whitespace kept, no normalisation, byte fallback | 2.45 | 100.0% | 100.0% |
| forced common words | 2.70 (+10%) | 100.0% | 100.0% |
| collapse whitespace | 2.45 | 97.0% | 2.3% |
| NFKC normalisation | 2.45 | 99.7% | 99.7% |
| all three | 2.70 | 96.7% | 2.3% |

| Input | Clean | With the mistake |
|---|---|---|
| далеко | да·ле·ко | д·**але**·ко (forced "але") |
| стаття | ста·ття | с·**та**·ття (forced "та") |
| `    return x` | `    return x` | `return x` (whitespace collapsed) |
| площа 25 м² | площа 25 м² | площа 25 **м2** (NFKC) |

The toy with all three mistakes lands on the same round-trip numbers as Kalorad v1, 96.7% of text and 2.3% of code. The tests in [`tests/test_pitfalls_plot.py`](tests/test_pitfalls_plot.py) pin each failure down on a tiny vocabulary.

## Method

- **Tokens per word**: tokens over words, a word being a run of letters or digits. No special tokens are added.
- **Ukrainian vs English**: total tokens of the 1,012 Ukrainian sentences over the total of their English originals (the "premium" of Petrov et al., 2023), with a 95% bootstrap interval over sentence pairs.
- **Round trip**: the share of texts for which `decode(encode(text)) == text`.
- Code is Python only; other languages would move the code column.

## References

- Petrov, La Malfa, Torr and Bibi, 2023. [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425).
- Maksymenko and Turuta, 2025. [Tokenization efficiency of current foundational large language models for the Ukrainian language](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1538165/full).
- NLLB Team, 2022. [No Language Left Behind](https://arxiv.org/abs/2207.04672) (FLORES-200).
- [tokka-bench](https://github.com/bgub/tokka-bench): a broader benchmark across 100 languages.
- Foroutan et al., 2025. [Parity-aware Byte-Pair Encoding](https://arxiv.org/abs/2508.04796): a BPE variant that picks merges to equalise token counts across languages, which is the cost this repository measures.

## License

Code: Apache-2.0, see [LICENSE](LICENSE). FLORES-200 is CC-BY-SA 4.0 and is downloaded, not redistributed.
