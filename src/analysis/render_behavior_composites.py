"""Combine approved behavior figures into labelled manuscript and slide panels."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SECTION = ROOT / "outputs/experiments/behavior_evidence/paper_analysis"


def combine(names, output, height=5.6, gap=.22, destination=None):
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
    target = Path(destination) if destination else ROOT / '.codex/reproductions/behavior_composites'
    target.mkdir(parents=True, exist_ok=True)
    fig.savefig(target / output, dpi=350, facecolor="white")
    plt.close(fig)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'.codex/reproductions/behavior_composites')
    args = parser.parse_args()
    combine(["top5_rank_transitions_percentages.png",
             "decision_cost_positive_scatter_boxplot_labeled.png"],
            "rank_transitions_and_cost.png", destination=args.output)
    from src.analysis.render_behavior_cases import render
    render(args.output)


if __name__ == "__main__":
    main()
