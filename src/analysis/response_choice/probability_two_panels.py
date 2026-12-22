"""Render the approved congestion/history Figure 11 using frozen fits."""

def render(output):
    from pathlib import Path
    import sys





    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np
    import pandas as pd
    from scipy.special import expit

    from src.analysis.response_choice import probability, probability_components, paths

    sandbox = Path(output)
    sandbox.mkdir(parents=True, exist_ok=True)
    probability.init()
    fit = probability.m["fit"]
    assert fit["linear_history"]
    history = probability.d.global_cumulative_unmet.to_numpy()
    positive = history > 0
    edges = np.quantile(history[positive], np.linspace(0, 1, 10))
    assert np.all(np.diff(edges) > 0)
    bins = np.zeros(history.size, dtype=int)
    bins[positive] = 1 + np.searchsorted(edges[1:-1], history[positive], side="right")
    count = np.bincount(bins, minlength=10)
    median_h = np.array([np.median(history[bins == i]) for i in range(10)])
    saved = pd.read_csv(paths.REPO/"outputs/experiments/decision_response/paper_analysis/support/probability_components/component_summary.csv")
    old_congestion = saved[saved.component.eq("congestion")].copy()
    resamples = paths.EXPERIMENT/"probability_change_20261118/bootstrap"
    agents = probability.B.AGENTS

    def changes(coefficients):
        gamma = coefficients[-1] / fit["history_scale"]
        odds = probability.candidate_log_odds(coefficients)
        return 100 * (expit(odds + gamma * history) - expit(odds))

    def average_by_bin(values, group, counts):
        return np.bincount(group, weights=values, minlength=10) / counts

    targets = {}
    boot = {agent: [] for agent in agents}
    for agent in agents:
        values = changes(probability.m[agent]["coef"])
        existing = saved[saved.component.eq("history") & saved.agent.eq(agent)].sort_values("bin")
        preexisting = average_by_bin(values, probability.ids, np.bincount(probability.ids, minlength=10))
        np.testing.assert_allclose(preexisting, existing.estimate, rtol=0, atol=1e-9)
        targets[agent] = average_by_bin(values, bins, count)

    for seed in probability_components.SEEDS:
        with np.load(resamples/f"{seed}.npz") as sample:
            for agent in agents:
                boot[agent].append(average_by_bin(changes(sample[f"{agent}_coef"]), bins, count))

    records = []
    for agent in agents:
        quantiles = np.quantile(np.asarray(boot[agent]), [.025, .25, .5, .75, .975], axis=0)
        for i in range(10):
            lo, q25, median, q75, hi = quantiles[:, i]
            records.append(dict(agent=agent, bin=i+1, count=count[i], H_median=median_h[i],
                                estimate=targets[agent][i], lo=lo, q25=q25, median=median, q75=q75, hi=hi))
    summary = pd.DataFrame(records)
    np.testing.assert_allclose(summary.loc[summary.bin.eq(1), ["estimate","lo","hi"]], 0, atol=0)
    print(summary[summary.agent.eq("complete")][["bin","count","H_median","estimate","lo","hi"]].round(3).to_string(index=False))

    styles = [
        ("complete", "endoRL agent", "#8064A2", -1),
        ("simplified", "exoRL agent", "#3979B9", 1),
    ]
    panels = [
        (old_congestion, "congestion_median", r"$\eta_{b_a}$",
         "Pre-decision congestion delay\nfor related trips (min/trip)", (-.8, 35), [0, 10, 20, 30], .42, .70),
        (summary, "H_median", r"$\xi\bar U$",
         "Cumulative unmet demand\n(days of normal network demand)", (-.6, 18), [0, 4, 8, 12, 16], .18, .30),
    ]
    old_min, old_max = min(saved.lo.min(), saved.estimate.min()), max(saved.hi.max(), saved.estimate.max())
    old_margin = (old_max-old_min) * .05
    limits_y = (old_min - old_margin, max(old_max, summary.hi.max()) + old_margin)
    rc = {
        "font.family": "Arial", "font.size": 16, "axes.labelsize": 17,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.titlesize": 18,
        "axes.linewidth": 1.1, "legend.fontsize": 16, "mathtext.fontset": "stixsans",
    }
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.25), sharey=True)
        fig.subplots_adjust(left=.125, right=.985, bottom=.22, top=.91, wspace=.075)
        descriptions = ("Mobility demand response sensitivity", "Unmet demand sensitivity")
        for ax, (data, x_col, coef, xlabel, limits_x, ticks, offset, width), description in zip(axes, panels, descriptions, strict=True):
            for agent, _, color, side in styles:
                rows = data.loc[data.agent.eq(agent)].sort_values("bin")
                box_stats = [
                    dict(med=row.median, q1=row.q25, q3=row.q75, whislo=row.lo, whishi=row.hi)
                    for row in rows.itertuples(index=False)
                ]
                x = rows[x_col].to_numpy() + side * offset
                ax.bxp(box_stats, positions=x, widths=width, showfliers=False, manage_ticks=False,
                       patch_artist=True,
                       boxprops=dict(facecolor=color+"35", edgecolor=color, linewidth=1.25),
                       medianprops=dict(color=color, linewidth=1.2),
                       whiskerprops=dict(color=color, linewidth=1), capprops=dict(color=color, linewidth=1))
                ax.scatter(x, rows.estimate, marker="D", s=20, c=color, edgecolors="white", linewidths=.35, zorder=4)
            ax.set(xlim=limits_x, ylim=limits_y, xticks=ticks, yticks=[0, 5, 10, 15])
            ax.set_title(f"{coef}   {description}", fontsize=13, pad=12)
            ax.title.set_y(1.02)
            ax.set_xlabel(xlabel, labelpad=10)
            ax.axhline(0, color="#333333", lw=1)
            ax.grid(axis="y", linestyle=(0, (1, 2.8)), color="#b4b4b4", alpha=.8)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_color("#333333")
        axes[0].set_ylabel("Mean change in predicted\nrepair choice probability (%)", labelpad=10)
        legend = axes[1].legend(
            handles=[Patch(facecolor=color+"35", edgecolor=color, label=label) for _,label,color,_ in styles],
            loc="upper left", bbox_to_anchor=(.025, .98), ncol=1, frameon=False,
            fontsize=13.5, handlelength=1.25, handletextpad=.45,
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for artist in [legend, axes[0].yaxis.label, *(ax.xaxis.label for ax in axes), *(ax.title for ax in axes)]:
            bbox = artist.get_window_extent(renderer)
            assert fig.bbox.contains(*bbox.p0) and fig.bbox.contains(*bbox.p1),artist
        for ax in axes:
            extent = ax.title.get_window_extent(renderer)
            assert ax.bbox.x0 <= extent.x0 <= extent.x1 <= ax.bbox.x1, ax.title.get_text()
        box = legend.get_window_extent(renderer)
        legend_left, legend_bottom = axes[1].transData.inverted().transform(box.p0)
        legend_right = axes[1].transData.inverted().transform(box.p1)[0]
        under_legend = summary[summary.H_median.between(legend_left-.35,legend_right+.35)]
        assert under_legend.hi.max() < legend_bottom
        assert np.allclose(axes[0].get_position().bounds[1::2], axes[1].get_position().bounds[1::2])
        fig.savefig(sandbox/"02_demand_response_probability_by_congestion.png", dpi=300, facecolor="white")
        plt.close(fig)
    summary.to_csv(sandbox/"history_summary.csv",index=False)
    old_congestion.to_csv(sandbox/"congestion_summary.csv",index=False)




    import json, hashlib
    metadata = {'source_preview': 'congestion_and_unmet_demand_20261207', 'renderer': 'src/analysis/response_choice/probability_two_panels.py', 'bootstrap_replicates': 300, 'panel_a': 'congestion term, congestion bins', 'panel_b': 'history term, zero history and nine positive-history quantile bins', 'model_refitted': False, 'legacy_component_summary': 'retained as diagnostic reference and unchanged panel(a) data', 'sha256': {'02_demand_response_probability_by_congestion.png': 'f99ea13bce73f9df7da8ad469f5d2c4e80fc12bdfd1c2c03e066274d7fb32fac', 'congestion_summary.csv': 'aa2784218af7c28a157aeb52c0341ce41836ceadf9ead2f83edfb2c2476ae0b8', 'history_summary.csv': 'd28ec182f3b845c902cdd7fda4c799c37d02abcde2faabc6e758bee21910e74b'}}
    metadata["sha256"] = {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in [sandbox/"02_demand_response_probability_by_congestion.png", sandbox/"history_summary.csv", sandbox/"congestion_summary.csv"]}
    (sandbox/"provenance.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
