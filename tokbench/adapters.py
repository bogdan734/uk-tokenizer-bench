from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Tokenizer:
    name: str
    vocab: int
    encode: Callable[[str], list[int]]
    decode: Callable[[list[int]], str]


PUBLIC = {
    "GPT-4o (o200k)": ("tiktoken", "o200k_base"),
    "Llama 3.1": ("hf", "unsloth/Llama-3.1-8B-Instruct"),
    "Qwen3": ("hf", "Qwen/Qwen3-8B"),
    "Gemma 3": ("hf", "unsloth/gemma-3-12b-it"),
    "Mistral-Nemo": ("hf", "unsloth/Mistral-Nemo-Instruct-2407"),
    "Lapa (Ukrainian)": ("hf", "lapa-llm/tokenizer"),
    "SmolLM2 (English)": ("hf", "HuggingFaceTB/SmolLM2-135M"),
}


def load(name: str, kind: str, source: str) -> Tokenizer:
    """kind is "hf" (a Hugging Face repo with tokenizer.json), "tiktoken" (an encoding name) or "sp"
    (a SentencePiece .model file). Special tokens are never added, so counts are of the text alone."""
    if kind == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding(source)
        return Tokenizer(name, enc.n_vocab, lambda t: enc.encode(t, disallowed_special=()), enc.decode)
    if kind == "sp":
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=str(Path(source)))
        return Tokenizer(name, sp.get_piece_size(), sp.encode, sp.decode)
    if kind == "hf":
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer as HFTokenizer

        tok = HFTokenizer.from_file(hf_hub_download(source, "tokenizer.json"))
        return Tokenizer(
            name,
            tok.get_vocab_size(),
            lambda t: tok.encode(t, add_special_tokens=False).ids,
            lambda ids: tok.decode(ids, skip_special_tokens=False),
        )
    raise ValueError(f"unknown tokenizer kind {kind!r}")
