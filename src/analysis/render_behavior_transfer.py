"""Plot mean system loss in simplified and complete environments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


METHODS = [
    ("static", "Rule-based:\nnormal flow"),
    ("dynamic", "Rule-based:\naccessibility"),
    ("ga", "Genetic\nalgorithm"),
    ("rl", "Reinforcement\nlearning"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    complete = json.loads(args.input.read_text(encoding="utf-8"))
    assert complete["complete"] is True
    summaries = complete["summaries"]
    simplified = [summaries[f"{key}_matched"]["mean_system_loss"] for key, _ in METHODS]
    complete_environment = [
        summaries[f"{key}_response7d"]["mean_system_loss"] for key, _ in METHODS
    ]
    assert all(np.isfinite(simplified)) and all(np.isfinite(complete_environment))

    x = np.arange(len(METHODS), dtype=float)
    width = 0.34
    # Sampled from the blue and light-orange legend swatches in the supplied Nature figure.
    simplified_color = "#006DB6"
    complete_color = "#F6AB58"

    with mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 21,
            "axes.labelsize": 23,
            "xtick.labelsize": 20,
            "ytick.labelsize": 20,
            "legend.fontsize": 21,
            "axes.linewidth": 1.2,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    ):
        fig, left = plt.subplots(figsize=(11.0, 7.5), constrained_layout=True)
        right = left.twinx()

        bars_left = left.bar(
            x - width / 2,
            simplified,
            width,
            color=simplified_color,
            edgecolor="none",
            linewidth=0,
            label="Environment: simplified behaviors",
            zorder=3,
        )
        bars_right = right.bar(
            x + width / 2,
            complete_environment,
            width,
            color=complete_color,
            edgecolor="none",
            linewidth=0,
            label="Environment: complete behaviors",
            zorder=3,
        )

        left.set_ylabel("Mean system loss\nsimplified behaviors", color="black")
        right.set_ylabel("Mean system loss\ncomplete behaviors", color="black")
        left.tick_params(axis="y", colors="black", width=1.1)
        right.tick_params(axis="y", colors="black", width=1.1)
        for axis in (left, right):
            for spine in axis.spines.values():
                spine.set_color("black")
                spine.set_visible(True)
        left.set_ylim(bottom=0)
        right.set_ylim(bottom=0)
        left.set_xticks(x, [label for _, label in METHODS])
        left.grid(axis="y", color="#858585", linestyle=(0, (1, 2.8)), linewidth=1.1, alpha=1.0, zorder=0)
        left.set_axisbelow(True)

        handles = [bars_left, bars_right]
        labels = [handle.get_label() for handle in handles]
        left.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=1,
            frameon=False,
            handlelength=1.8,
            columnspacing=2.0,
        )

        output = args.output.with_suffix(".png")
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
