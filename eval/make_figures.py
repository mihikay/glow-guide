"""Charts for the README from the saved reports.

    PYTHONPATH=src python eval/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS, DOCS = ROOT / "reports", ROOT / "docs"
BLUE, GRAY, TEXT, TEXT2 = "#257de0", "#b8c4d3", "#191919", "#666666"


def ablation_chart(split: str = "dev") -> None:
    r = json.loads((REPORTS / f"retrieval_{split}.json").read_text())
    panels = [
        ("Recommendations: precision@5", r["recommend"], "precision@5",
         ["hybrid_rerank, no filters", "bm25", "hybrid", "dense", "hybrid_rerank"],
         ["Full stack, filters off", "Keyword only", "Hybrid", "AI search only", "Full stack"]),
        ("Review mining: right review ranked first", r["reviews"], "hit@1",
         ["hybrid_rerank, no product restriction", "bm25", "hybrid", "dense", "hybrid_rerank"],
         ["Full stack, no product scope", "Keyword only", "Hybrid", "AI search only", "Full stack"]),
        ("Ingredient facts: right fact ranked first", r["ingredients"], "hit@1",
         ["bm25", "hybrid", "dense", "hybrid_rerank", "agent lookup (name match + search)"],
         ["Keyword only", "Hybrid", "AI search only", "Hybrid + rerank", "Name match first"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=150)
    for ax, (title, data, metric, keys, labels) in zip(axes, panels):
        vals = [data[k][metric] * 100 for k in keys]
        colors = [BLUE if i == len(keys) - 1 else GRAY for i in range(len(keys))]
        bars = ax.barh(labels, vals, color=colors, height=0.6, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", fontsize=10, color=TEXT)
        ax.set_xlim(0, 112)
        ax.set_title(title, fontsize=11.5, color=TEXT, loc="left", pad=10)
        ax.tick_params(axis="y", labelsize=10, colors=TEXT, length=0)
        ax.tick_params(axis="x", labelsize=9, colors=TEXT2)
        ax.xaxis.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
    fig.suptitle(f"What each part of the search stack adds ({split} questions)", fontsize=13, color=TEXT, x=0.01,
                 ha="left", y=1.02)
    fig.tight_layout()
    fig.savefig(DOCS / "retrieval_ablation.png", bbox_inches="tight", facecolor="white")
    print("saved docs/retrieval_ablation.png")


if __name__ == "__main__":
    ablation_chart()
