"""Draw the approved combined damage topology comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr

from src.analysis.advantage_patterns import ROOT, digest, experiment, read, write

FIGURE = "07_topology_comparison.png"
SNAPSHOT = ROOT / "outputs/deliverable/result_data/8"
BOOTSTRAP_SEED = 20261119
BOOTSTRAP_REPLICATES = 5000
CIRCLE_FLOW_RATIO = .50


def damaged_cycles(edges, durations):
    """Yield road IDs for each undirected simple cycle in the damaged subgraph."""
    adjacency = {}
    for road in durations:
        u, v = edges.loc[road, ["u", "v"]].astype(int)
        adjacency.setdefault(u, {})[v] = road
        adjacency.setdefault(v, {})[u] = road

    def visit(path, roads):
        for node, road in sorted(adjacency[path[-1]].items()):
            if node == path[0] and len(path) >= 3 and path[1] < path[-1]:
                yield (*roads, road)
            elif node > path[0] and node not in path:
                yield from visit((*path, node), (*roads, road))

    for start in sorted(adjacency):
        yield from visit((start,), ())


def calculate(frames):
    """Use verified Star and Line data and evaluate Circle on the same scenarios."""
    folder = experiment()
    source = folder / "returned/results_v2"
    edges = pd.read_csv(source / "edges.csv").set_index("edge_id")
    assert len(edges) == len(edges[["u", "v"]].apply(frozenset, axis=1).unique())
    flow = pd.read_csv(source / "normal_flow.csv").set_index("edge_id")["normal_two_way_flow"]
    population = frames["balanced_junction"][["scenario", "advantage"]]
    advantage = population.set_index("scenario")["advantage"]
    parts = []
    for family, key in [("Star", "balanced_junction"), ("Line", "balanced_continuous_chain")]:
        frame = frames[key]
        parts.append(frame.loc[frame.selected, ["scenario", "joint_duration", "advantage"]].assign(family=family))

    circles = []
    matching_roads = set()
    for split in ("development", "holdout"):
        for world in read(source / f"{split}_scenarios.json"):
            durations = {road["edge_id"]: road["true_duration"] for road in world["roads"]}
            joint_durations = []
            for roads in damaged_cycles(edges, durations):
                normal = flow.loc[list(roads)]
                if normal.min() / normal.max() >= CIRCLE_FLOW_RATIO:
                    joint_durations.append(np.prod([durations[road] for road in roads]) ** (1 / len(roads)))
                    matching_roads.add(tuple(sorted(roads)))
            if joint_durations:
                scenario = world["scenario_id"]
                circles.append(dict(scenario=scenario, joint_duration=float(np.mean(joint_durations)),
                                    advantage=float(advantage.loc[scenario]), family="Circle"))

    selected = pd.concat([*parts, pd.DataFrame(circles)], ignore_index=True)
    excluded = population.loc[~population.scenario.isin(selected.scenario)].copy()
    assert selected.family.value_counts().to_dict() == {"Star": 200, "Line": 148, "Circle": 13}
    band, stats = fit_trend(selected)
    stats.update(
        selected_mean=float(selected.drop_duplicates("scenario").advantage.mean()),
        excluded_mean=float(excluded.advantage.mean()),
        excluded_scenarios=len(excluded),
        circle_flow_ratio=CIRCLE_FLOW_RATIO,
        qualifying_circles=[list(roads) for roads in sorted(matching_roads)],
        experiment=folder.relative_to(ROOT).as_posix(),
        source_manifest_sha256=digest(folder / "artifact_manifest.json"),
    )
    return selected, excluded, band, stats


def fit_trend(selected):
    """Fit scenario-family points and resample scenarios for the pointwise band."""
    x, y = selected.joint_duration.to_numpy(), selected.advantage.to_numpy()
    fit = linregress(x, y)
    grid = np.linspace(x.min(), x.max(), 200)
    codes, scenarios = pd.factorize(selected.scenario)
    n = len(scenarios)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    predictions = []
    for _ in range(BOOTSTRAP_REPLICATES):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[codes]
        mx, my = np.average(x, weights=weights), np.average(y, weights=weights)
        slope = np.sum(weights * (x - mx) * (y - my)) / np.sum(weights * (x - mx) ** 2)
        predictions.append(my + slope * (grid - mx))
    lower, upper = np.quantile(predictions, [.025, .975], axis=0)
    band = pd.DataFrame(dict(x=grid, trend=fit.intercept + fit.slope * grid, lower=lower, upper=upper))
    stats = dict(
        selected_scenarios=n, selected_points=len(selected), counts=selected.family.value_counts().to_dict(),
        pearson=float(pearsonr(x, y).statistic), slope=float(fit.slope), intercept=float(fit.intercept),
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=BOOTSTRAP_REPLICATES,
    )
    return band, stats


def draw(selected, excluded, band, stats, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected_scenarios = selected.drop_duplicates("scenario")
    assert selected.groupby("scenario")["advantage"].nunique().eq(1).all()
    assert not selected.duplicated(["scenario", "family"]).any()
    assert len(selected_scenarios) == 272 and len(selected) == 361
    assert len(excluded) == excluded.scenario.nunique() == 728
    assert set(selected.scenario).isdisjoint(excluded.scenario)
    assert selected.advantage.notna().all() and excluded.advantage.notna().all()

    with plt.rc_context({
        "font.family": "Arial", "font.size": 14, "axes.labelsize": 15,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 15,
        "legend.frameon": False, "axes.edgecolor": "#333333", "axes.linewidth": 1.0,
        "axes.axisbelow": True,
    }):

        fig = plt.figure(figsize=(7.25, 6.2))
        # Keep the data panels' physical size while making room for larger text.
        left = fig.add_axes([.126, .72 / 6.2, .635, 4.278 / 6.2])
        right = fig.add_axes([.785, .72 / 6.2, .188, 4.278 / 6.2], sharey=left)

        shapes = [
            ("Star", "#17649A", "o", 26, .78),
            ("Line", "#85489B", "^", 35, .82),
            ("Circle", "#DD8C2D", "D", 36, .93),
        ]
        point_handles = []
        for family, color, marker, size, opacity in shapes:
            points = selected.loc[selected.family.eq(family)]
            artist = left.scatter(
                points.joint_duration, points.advantage, marker=marker, s=size,
                c=color, alpha=opacity, edgecolors="white", linewidths=.35,
                label=family, zorder=3 + len(point_handles),
            )
            point_handles.append(artist)

        left.fill_between(band.x, band.lower, band.upper, color="#777777", alpha=.14, linewidth=0, zorder=1)
        trend, = left.plot(band.x, band.trend, color="#222222", lw=2.1, label="Combined trend", zorder=7)
        left.set(
            xlabel="Joint repair duration (days)", ylabel="RL improvement over GA (%)",
            ylim=(-25, 37), yticks=[-20, -10, 0, 10, 20, 30],
            xlim=(selected.joint_duration.min() - .5, selected.joint_duration.max() + .5),
            xticks=np.arange(2, 15, 2),
        )
        left.text(
            .037, .974, f"Pearson r = {stats['pearson']:.3f}\nSlope = {stats['slope']:+.3f} percentage/day",
            transform=left.transAxes, va="top", fontsize=11.4, color="#333333",
        )

        rng = np.random.default_rng(20261124)
        right.scatter(
            rng.uniform(.08, .92, len(excluded)), excluded.advantage, marker="o",
            s=11, color="#9299A1", alpha=.24, edgecolors="none", zorder=2,
        )
        right.set(xlim=(0, 1), xticks=[])
        right.tick_params(axis="y", left=False, labelleft=False)

        selected_mean = selected_scenarios.advantage.mean()
        excluded_mean = excluded.advantage.mean()
        mean_lines = []
        for ax, title, values, mean in [
            (left, "Selected", selected_scenarios, selected_mean),
            (right, "Not selected", excluded, excluded_mean),
        ]:
            for tick in [-20, -10, 10, 20, 30]:
                ax.axhline(tick, color="#B9BEC4", ls=":", lw=.85, zorder=0)
            ax.axhline(0, color="#333333", lw=1.0, zorder=1.6)
            mean_lines.append(ax.axhline(mean, color="#626C77", ls=(0, (4, 3)), lw=1.6, zorder=6))
            ax.set_title(f"{title} (n = {len(values)})", fontsize=13, pad=8)
            ax.text(
                .97, mean + .7, f"{mean:.2f}%", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=10.5, color="#4E5964",
                zorder=8, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
            )

        fig.legend(
            [*point_handles, trend, mean_lines[0]],
            ["Star", "Line", "Circle", "Combined\ntrend", "Group\nmean"],
            loc="upper center", bbox_to_anchor=(.5495, .995), ncol=5,
            markerscale=1.9, handlelength=1.25, handletextpad=.35, columnspacing=.8,
        )
        fig.savefig(destination, dpi=300, bbox_inches="tight", pad_inches=.12)
        plt.close(fig)


def render(output, frames):
    selected, excluded, band, stats = calculate(frames)
    support = output / "support" / "topology_comparison"
    support.mkdir(parents=True, exist_ok=True)
    selected.to_csv(support / "selected_points.csv", index=False)
    excluded.to_csv(support / "excluded_scenarios.csv", index=False)
    band.to_csv(support / "trend_band.csv", index=False)
    draw(selected, excluded, band, stats, output / FIGURE)
    stats["artifact_sha256"] = {
        file.name: digest(file)
        for file in [*sorted(support.glob("*.csv")), output / FIGURE]
    }
    write(support / "statistics.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SNAPSHOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selected = pd.read_csv(args.source / "selected_points.csv")
    excluded = pd.read_csv(args.source / "excluded_scenarios.csv")
    band = pd.read_csv(args.source / "trend_band.csv")
    stats = read(args.source / "statistics.json")
    args.output.mkdir(parents=True, exist_ok=True)
    draw(selected, excluded, band, stats, args.output / FIGURE)


if __name__ == "__main__":
    main()
