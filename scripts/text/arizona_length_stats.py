"""Calculate average article character length before and after text cleaning
for the Arizona corpus, and plot both distributions in a single histogram.

Reads:
  data/derived/text/arizona.articles.jsonl   (raw wikitext)
  data/derived/cleaned/arizona.cleaned.jsonl (cleaned full_text)

Writes:
  data/derived/figures/arizona_cleaning_length_histogram.png
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

# Ensure writable matplotlib cache directory and headless backend
cache_dir = ROOT_DIR / ".cache" / "matplotlib"
cache_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(cache_dir)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAW_PATH = ROOT_DIR / "data" / "derived" / "text" / "arizona.articles.jsonl"
CLEANED_PATH = ROOT_DIR / "data" / "derived" / "cleaned" / "arizona.cleaned.jsonl"
OUT_FIG = ROOT_DIR / "data" / "derived" / "figures" / "arizona_cleaning_length_histogram.png"


def load_lengths(path: Path, field: str) -> np.ndarray:
    """Return character lengths of `field` for every record in a JSONL file."""
    lengths = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            lengths.append(len(rec.get(field, "") or ""))
    return np.array(lengths, dtype=np.int64)


def main() -> None:
    raw_lengths = load_lengths(RAW_PATH, "wikitext")
    cleaned_lengths = load_lengths(CLEANED_PATH, "full_text")

    raw_mean = float(np.mean(raw_lengths))
    cleaned_mean = float(np.mean(cleaned_lengths))
    reduction_pct = (1.0 - cleaned_mean / raw_mean) * 100.0

    print(f"Arizona corpus articles: {len(raw_lengths):,} raw | {len(cleaned_lengths):,} cleaned")
    print(f"Average characters before cleaning: {raw_mean:,.2f}")
    print(f"Average characters after cleaning:  {cleaned_mean:,.2f}")
    print(f"Mean length reduction:              {raw_mean - cleaned_mean:,.2f} chars ({reduction_pct:.1f}%)")

    # Clip display range at 60,000 chars so the main distribution is readable
    # (extreme raw markup outliers go up to >300k chars)
    x_max = 60_000
    bins = np.linspace(0, x_max, 51)
    n_raw_tail = int(np.sum(raw_lengths > x_max))
    n_cleaned_tail = int(np.sum(cleaned_lengths > x_max))

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    ax.hist(
        raw_lengths,
        bins=bins,
        alpha=0.55,
        color="#2563eb",
        edgecolor="#1d4ed8",
        linewidth=0.7,
        label=f"Before cleaning (raw wikitext, mean = {raw_mean:,.0f} chars)",
    )
    ax.hist(
        cleaned_lengths,
        bins=bins,
        alpha=0.60,
        color="#ea580c",
        edgecolor="#c2410c",
        linewidth=0.7,
        label=f"After cleaning (full_text, mean = {cleaned_mean:,.0f} chars)",
    )

    ax.axvline(raw_mean, color="#1e40af", linestyle="--", linewidth=1.8)
    ax.axvline(cleaned_mean, color="#9a3412", linestyle="--", linewidth=1.8)

    ax.set_title(
        "Arizona Corpus: Article Character Length Before vs. After Cleaning",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Article Length (characters)", fontsize=11)
    ax.set_ylabel("Number of Articles", fontsize=11)
    ax.set_xlim(0, x_max)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=9.5)

    ax.text(
        0.985,
        0.78,
        f"N = {len(raw_lengths):,} articles\n"
        f"Mean reduction: {reduction_pct:.1f}%\n"
        f"Truncated tail (> {x_max:,} chars): {n_raw_tail} raw, {n_cleaned_tail} cleaned",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    plt.tight_layout()
    plt.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved histogram -> {OUT_FIG}")


if __name__ == "__main__":
    main()
