import argparse
import json
from collections.abc import Sequence
from pathlib import Path

SURFACE, INK, MUTED, GRID = "#0D0A1A", "#F5EFE6", "#A39FCB", "#221B45"
PUBLIC, OURS = "#0891B2", "#B08A30"


def figure(public: dict, kalorad: dict, out: Path) -> None:
    """Tokens per Ukrainian word for every tokenizer, lowest first, with the Ukrainian/English cost ratio."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [(n, r, PUBLIC) for n, r in public.items()] + [(n, r, OURS) for n, r in kalorad.items()]
    rows.sort(key=lambda x: -x[1]["tokens_per_word"]["uk"])
    fig, ax = plt.subplots(figsize=(10, 0.3 * len(rows) + 0.9), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ys = range(len(rows))
    ax.barh(ys, [r["tokens_per_word"]["uk"] for _, r, _ in rows], color=[c for _, _, c in rows], height=0.7, zorder=2)
    for y, (_, r, _) in zip(ys, rows, strict=True):
        ax.text(
            r["tokens_per_word"]["uk"] + 0.05,
            y,
            f"{r['tokens_per_word']['uk']:.2f}   ×{r['uk_over_en']:.2f} vs English",
            va="center",
            color=INK,
            fontsize=9,
        )
    ax.set_yticks(list(ys), [n for n, _, _ in rows], color=INK, fontsize=9)
    ax.set_xlabel("tokens per Ukrainian word, FLORES-200 devtest (lower is cheaper)", color=MUTED, fontsize=8)
    ax.set_xlim(0, max(r["tokens_per_word"]["uk"] for _, r, _ in rows) * 1.35)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    from matplotlib.patches import Patch

    handles = [
        Patch(color=PUBLIC, label="public tokenizers"),
        Patch(color=OURS, label="Kalorad vocabularies, by version"),
    ]
    ax.legend(handles=handles, frameon=False, labelcolor=INK, fontsize=9, loc="upper right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def table(rows: dict) -> str:
    lines = [
        (
            "| Tokenizer | Vocabulary | Tokens per word, uk / en / ru | Ukrainian vs English (95% CI) | "
            "Characters per token, code | Round trip, text / code |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        t, ci = r["tokens_per_word"], r["uk_over_en_ci"]
        vocab = f"{r['vocab']:,}" if r["vocab"] else "not disclosed"
        lines.append(
            f"| {name} | {vocab} | {t['uk']:.2f} / {t['en']:.2f} / {t['ru']:.2f} | "
            f"×{r['uk_over_en']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | {r['chars_per_token']['code']:.2f} | "
            f"{100 * r['round_trip_text']:.1f}% / {100 * r['round_trip_code']:.1f}% |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(prog="python -m tokbench.plot", description="Draw the chart, print the tables.").parse_args(
        argv
    )
    public = json.loads(Path("results/public.json").read_text())
    kalorad = json.loads(Path("results/kalorad.json").read_text())
    figure(public, kalorad, Path("assets/tokens_per_word.png"))
    print(table(public), "\n")
    print(table(kalorad))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
