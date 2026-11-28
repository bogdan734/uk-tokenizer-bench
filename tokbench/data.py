import sysconfig
import tarfile
import urllib.request
from pathlib import Path

DATA_DIR = Path("data")
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
LANGS = {"uk": "ukr_Cyrl", "en": "eng_Latn", "ru": "rus_Cyrl", "pl": "pol_Latn"}
CODE_FILES = 300


def flores(lang: str) -> list[str]:
    """The 1,012 FLORES-200 devtest sentences of one language; line i is the same sentence in every language."""
    path = DATA_DIR / "flores200_dataset" / "devtest" / f"{LANGS[lang]}.devtest"
    if not path.exists():
        archive = DATA_DIR / "flores200_dataset.tar.gz"
        DATA_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(FLORES_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(DATA_DIR, filter="data")
    return path.read_text(encoding="utf-8").splitlines()


def code_files(n: int = CODE_FILES, max_bytes: int = 60_000) -> list[str]:
    """n Python files from the standard library of the running interpreter: public code that every
    reader already has. Every k-th file in sorted order, test packages and very large files skipped."""
    root = Path(sysconfig.get_paths()["stdlib"])
    files = sorted(
        p
        for p in root.rglob("*.py")
        if "test" not in p.parts and "site-packages" not in p.parts and p.stat().st_size <= max_bytes
    )
    step = max(1, len(files) // n)
    return [p.read_text(encoding="utf-8", errors="strict") for p in files[::step][:n]]


def sample_text() -> str:
    """Training text for the toy vocabularies: Ukrainian and English web text (data/sample.txt, built by
    `python -m tokbench.pitfalls --fetch`) plus the standard-library code above."""
    return (DATA_DIR / "sample.txt").read_text(encoding="utf-8")
