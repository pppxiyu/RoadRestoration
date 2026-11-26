"""Combine approved behavior figures into labelled manuscript and slide panels."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SECTION = ROOT / "outputs/sections/1-behavior_effects"


def combine(names, output, height=5.6, gap=.22):
    images = [Image.open(SECTION / name).convert("RGB") for name in names]
    widths = [height * im.width / im.height for im in images]
    margin, heading = .08, .36
    width = sum(widths) + gap + 2 * margin
    total_height = height + heading + margin
    fig = plt.figure(figsize=(width, total_height), facecolor="white")
    x = margin
    for label, im, panel_width in zip(("(a)", "(b)"), images, widths):
        ax = fig.add_axes([x / width, margin / total_height,
                           panel_width / width, height / total_height])
        ax.imshow(im)
        ax.axis("off")
        fig.text((x + panel_width / 2) / width,
                 (margin + height + .07) / total_height, label,
                 ha="center", va="bottom", fontsize=20,
                 fontfamily="Arial", fontweight="bold")
        x += panel_width + gap
    fig.savefig(SECTION / output, dpi=350, facecolor="white")
    plt.close(fig)


def main():
    combine(["top5_rank_transitions_percentages.png",
             "decision_cost_positive_scatter_boxplot_labeled.png"],
            "rank_transitions_and_cost.png")
    combine(["additional_flow_static.png", "additional_congestion_static.png"],
            "paired_mechanism_cases.png")


if __name__ == "__main__":
    main()
