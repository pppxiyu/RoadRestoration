"""Compute and draw the three probability contrasts from frozen choice fits."""

import argparse
import hashlib
import json
from pathlib import Path

from . import paths

FIGURE = "02_demand_response_probability_by_congestion.png"
SUPPORT = "probability_components"
COMPONENTS = ("combined", "congestion", "history")
SEEDS = range(881000, 881300)


def calculate():
    from . import probability as probability
    import numpy as np
    import pandas as pd
    from scipy.special import expit

    probability.init()
    fit = probability.m["fit"]
    if not fit.get("linear_history"):
        raise ValueError("This decomposition requires the linear demand history model.")

    agents = probability.B.AGENTS
    history = probability.d.global_cumulative_unmet.to_numpy()
    indices = [probability.ids == index for index in range(10)]
    medians = [probability.d.od_congestion[take].median() for take in indices]
    archived = paths.EXPERIMENT / "probability_change_20261118"

    def aggregate(coefficients):
        # Express the response coefficients at the uncentered history origin H=0.
        gamma = coefficients[-1] / fit["history_scale"]
        beta = coefficients[:10] / fit["scale"][:10] - gamma * fit["history_mean"]
        congestion_term = beta[probability.ids]
        history_term = gamma * history
        increments = np.column_stack(
            (congestion_term + history_term, congestion_term, history_term)
        )
        np.testing.assert_allclose(
            increments[:, 0], probability.H @ coefficients, atol=1e-10, rtol=0
        )
        log_odds = probability.candidate_log_odds(coefficients)
        changes = 100 * (expit(log_odds[:, None] + increments) - expit(log_odds[:, None]))
        return np.stack([changes[take].mean(axis=0) for take in indices])

    estimates = {agent: aggregate(probability.m[agent]["coef"]) for agent in agents}
    reference = pd.read_csv(archived / "probability_change_summary.csv")
    for agent in agents:
        original = reference.loc[
            reference.agent.eq(agent) & reference.metric.eq("change_1") & reference.bin.gt(0)
        ].sort_values("bin")
        np.testing.assert_allclose(estimates[agent][:, 0], original.estimate, atol=1e-9, rtol=0)

    samples = {agent: [] for agent in agents}
    maximum_error = 0.0
    for seed in SEEDS:
        with np.load(archived / "bootstrap" / f"{seed}.npz") as sample:
            for agent in agents:
                values = aggregate(sample[f"{agent}_coef"])
                observed = sample[agent][1:, 0]
                maximum_error = max(maximum_error, float(np.max(np.abs(values[:, 0] - observed))))
                samples[agent].append(values)
    if maximum_error >= 1e-8:
        raise ValueError(f"Combined probabilities differ from the frozen contrasts by {maximum_error}.")

    records = []
    for agent in agents:
        intervals = np.quantile(np.stack(samples[agent]), [.025, .25, .5, .75, .975], axis=0)
        for i, median_congestion in enumerate(medians):
            for k, component in enumerate(COMPONENTS):
                lo, q25, median, q75, hi = intervals[:, i, k]
                records.append(dict(scale="probability", agent=agent, bin=i + 1,
                                    component=component, congestion_median=median_congestion,
                                    estimate=estimates[agent][i, k], lo=lo, q25=q25,
                                    median=median, q75=q75, hi=hi))
    return pd.DataFrame(records), maximum_error


def draw(summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    summary = summary.loc[summary.scale.eq("probability")]
    assert len(summary) == 60 and not summary.duplicated(["agent", "component", "bin"]).any()
    styles = [
        ("complete", "endoRL agent", "#8064A2", -.42),
        ("simplified", "exoRL agent", "#3979B9", .42),
    ]
    titles = [
        ("combined", r"$\beta_{b(C_a)} + \gamma H$"),
        ("congestion", r"$\beta_{b(C_a)}$"),
        ("history", r"$\gamma H$"),
    ]
    with plt.rc_context({
        "font.family": "Arial", "font.size": 16, "axes.labelsize": 17,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.titlesize": 18,
        "axes.linewidth": 1.1, "legend.fontsize": 16, "mathtext.fontset": "stixsans",
    }):
        fig, axes = plt.subplots(1, 3, figsize=(16.3 * .75, 6), sharex=True, sharey=True)
        fig.subplots_adjust(left=.104, right=.983, bottom=.21, top=.885, wspace=.055)
        for ax, (component, coefficient) in zip(axes, titles, strict=True):
            for agent, _, color, offset in styles:
                rows = summary.loc[summary.component.eq(component) & summary.agent.eq(agent)].sort_values("bin")
                assert rows.bin.tolist() == list(range(1, 11))
                box_stats = [
                    dict(med=row.median, q1=row.q25, q3=row.q75, whislo=row.lo, whishi=row.hi)
                    for row in rows.itertuples(index=False)
                ]
                x = rows.congestion_median.to_numpy() + offset
                ax.bxp(
                    box_stats, positions=x, widths=.70, showfliers=False, manage_ticks=False,
                    patch_artist=True, boxprops=dict(facecolor=color + "35", edgecolor=color, linewidth=1.25),
                    medianprops=dict(color=color, linewidth=1.2),
                    whiskerprops=dict(color=color, linewidth=1), capprops=dict(color=color, linewidth=1),
                )
                ax.scatter(x, rows.estimate, marker="D", s=20, c=color, edgecolors="white", linewidths=.35, zorder=4)
            ax.set_title(coefficient, pad=9)
            ax.set_xlim(-.8, 35)
            ax.set_xticks([0, 10, 20, 30])
            ax.set_yticks([0, 5, 10, 15])
            ax.axhline(0, color="#333333", lw=1)
            ax.grid(axis="y", linestyle=(0, (1, 2.8)), color="#b4b4b4", alpha=.8)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_color("#333333")

        axes[0].set_ylabel("Mean change in predicted\nrepair choice probability (%)", labelpad=10)
        xlabel = fig.supxlabel(
            "Pre-decision congestion delay for related trips (min/trip)", y=.065, fontsize=18
        )
        legend = axes[2].legend(
            handles=[Patch(facecolor=color + "35", edgecolor=color, label=label) for _, label, color, _ in styles],
            loc="upper left", bbox_to_anchor=(.025, .98), ncol=1, frameon=False,
            fontsize=13.5, handlelength=1.25, handletextpad=.45, columnspacing=1.0,
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for artist in [legend, xlabel, axes[0].yaxis.label, *(ax.title for ax in axes)]:
            assert fig.bbox.contains(*artist.get_window_extent(renderer).p0)
            assert fig.bbox.contains(*artist.get_window_extent(renderer).p1)
        legend_bounds = legend.get_window_extent(renderer)
        assert axes[2].bbox.contains(*legend_bounds.p0) and axes[2].bbox.contains(*legend_bounds.p1)
        right = axes[2]
        history = summary.loc[summary.component.eq("history")]
        legend_x_right = right.transData.inverted().transform(legend_bounds.p1)[0]
        visible_under_legend = history.loc[history.congestion_median - .42 - .35 < legend_x_right]
        assert legend_bounds.y0 > right.transData.transform((0, visible_under_legend.hi.max()))[1]

        fig.savefig(destination, dpi=220, facecolor="white")
        plt.close(fig)


def render(output, summary_path=None):
    import pandas as pd

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if summary_path is not None:
        draw(pd.read_csv(summary_path), output / FIGURE)
        return
    summary, maximum_error = calculate()
    support = output / "support" / SUPPORT
    support.mkdir(parents=True, exist_ok=True)
    table = support / "component_summary.csv"
    summary.to_csv(table, index=False)
    # Reuse the serialized values so this render and the public redraw agree.
    draw(pd.read_csv(table), output / FIGURE)
    artifacts = [table, output / FIGURE, paths.EXPERIMENT / "archive_manifest.json"]
    metadata = dict(
        archive=paths.EXPERIMENT.name, bootstrap_replicates=len(SEEDS),
        first_bootstrap_seed=SEEDS.start, last_bootstrap_seed=SEEDS.stop - 1,
        combined_reconstruction_max_error=maximum_error,
        sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts},
    )
    (support / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Redraw from the saved plotting CSV.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the rendered PNG.")
    args = parser.parse_args()
    if args.summary is None:
        from .pipeline import verify
        verify(deep=False)
    render(args.output, args.summary)


if __name__ == "__main__":
    main()
