"""Recompute the retained scenario patterns and the combined topology figure.

No threshold search, simulation, policy fitting or temporary-folder dependency.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr, spearmanr

from src import config

ROOT = Path(__file__).resolve().parents[2]
PROFILE = 'advantage_patterns'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def experiment():
    return ROOT / config.results_profile(PROFILE)['experiment']


def check_inputs(folder):
    manifest = read(folder / 'artifact_manifest.json')['files']
    for rel, expected in manifest.items():
        path = (folder / rel).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or digest(path) != expected:
            raise ValueError(f'Missing or changed pattern input: {rel}')
    return len(manifest)


def contained(short, long):
    return len(long) > len(short) and any(
        long[i:i + len(short)] in (short, short[::-1])
        for i in range(len(long) - len(short) + 1))


def chain_catalog(paths, edges, max_length):
    """Count each assigned path flow once per contiguous undirected simple chain."""
    through = {}
    for path in paths:
        order = path['road_order']
        seen = set()
        for length in range(3, min(len(order), max_length) + 1):
            for start in range(len(order) - length + 1):
                chain = tuple(order[start:start + length])
                nodes = edges.loc[list(chain), ['u', 'v']].to_numpy().ravel()
                if len(set(chain)) == length and len(set(nodes)) == length + 1:
                    seen.add(min(chain, chain[::-1]))
        for chain in seen:
            through[chain] = through.get(chain, 0.) + path['flow']
    return [(chain, through[chain]) for chain in sorted(through, key=lambda c: (len(c), c)) if through[chain] > 0]


def metrics(frame):
    selected = frame[frame.selected]
    x, y = selected.joint_duration.to_numpy(), selected.advantage.to_numpy()
    fit = linregress(x, y)
    return dict(n=len(selected), pearson=float(pearsonr(x, y).statistic),
                spearman=float(spearmanr(np.round(x, 10), y).statistic),
                slope_percentage_points_per_day=float(fit.slope), intercept=float(fit.intercept))


def trend_band(x, y, grid, seed, replicates=5000):
    """Pointwise percentile interval for the mean OLS trend, resampling scenarios.

    Conditions are fixed. This does not account for prior threshold selection
    and is not an interval for individual scenario outcomes.
    """
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(x), size=(replicates, len(x)))
    bx, by = x[indices], y[indices]
    mx, my = bx.mean(axis=1), by.mean(axis=1)
    dx, dy = bx - mx[:, None], by - my[:, None]
    denominator = (dx * dx).sum(axis=1)
    if np.any(denominator <= 0):
        raise ValueError('A bootstrap sample has no variation in repair duration')
    slopes = (dx * dy).sum(axis=1) / denominator
    predictions = (my - slopes * mx)[:, None] + slopes[:, None] * grid
    return np.quantile(predictions, [.025, .975], axis=0)


def calculate():
    folder = experiment()
    verified = check_inputs(folder)
    data = folder / 'returned/results_v2'
    protocol = read(folder / 'pattern_protocol.json')
    worlds = list(itertools.chain.from_iterable(read(data / f'{part}_scenarios.json') for part in ['development', 'holdout']))
    ids = [w['scenario_id'] for w in worlds]
    losses = pd.concat([pd.read_csv(data / f'{part}_paired.csv') for part in ['development', 'holdout']]).set_index('scenario')
    assert len(ids) == len(set(ids)) == len(losses) == 1000 and set(ids) == set(losses.index)
    losses = losses.loc[ids]
    for method in ['RL', 'GA', 'accessibility']:
        np.testing.assert_allclose(losses[f'{method}_objective'], .5 * (losses[f'{method}_time_loss'] + losses[f'{method}_flow_loss']), atol=1e-10, rtol=0)
    y = 100 * (losses.GA_objective - losses.RL_objective) / losses.GA_objective
    np.testing.assert_allclose(y, losses.advantage_GA_pct, atol=1e-10, rtol=0)
    edges = pd.read_csv(data / 'edges.csv').set_index('edge_id').join(pd.read_csv(data / 'normal_flow.csv').set_index('edge_id'))
    assert len(edges) == 38 and edges.normal_two_way_flow.notna().all()
    paths = read(folder / 'inputs/normal_path_order.json')
    # Confirm path directions/connectivity and reconstruct every normal road flow.
    path_flow = dict.fromkeys(edges.index, 0.)
    for path in paths:
        node = path['origin']
        for road in path['road_order']:
            edge = edges.loc[road]
            assert node in (edge.u, edge.v)
            node = int(edge.v if node == edge.u else edge.u)
            path_flow[road] += path['flow']
        assert node == path['destination'] and path['flow'] >= 0
    np.testing.assert_allclose([path_flow[e] for e in edges.index], edges.normal_two_way_flow, rtol=0, atol=1e-7)
    durations = []
    for world in worlds:
        roads = world['roads']
        assert len(roads) == len({r['edge_id'] for r in roads}) == 11
        assert all(r['true_duration'] > 0 and r['true_severity'] > 0 for r in roads)
        durations.append({r['edge_id']: r['true_duration'] for r in roads})
    node_structures = []
    for node in sorted(set(edges.u) | set(edges.v)):
        roads = tuple(edges.index[(edges.u == node) | (edges.v == node)])
        flow = edges.loc[list(roads), 'normal_two_way_flow']
        if len(roads) >= protocol['junction']['minimum_roads'] and flow.min() / flow.max() >= protocol['junction']['flow_similarity_min']:
            node_structures.append((f'node_{node}', roads, float(flow.min() / flow.max()), None))
    catalog = chain_catalog(paths, edges, max(map(len, durations)))
    chain_structures = []
    for roads, through in catalog:
        flow = edges.loc[list(roads), 'normal_two_way_flow']
        if flow.min() / flow.max() >= protocol['chain']['flow_similarity_min'] and through >= protocol['chain']['through_flow_min']:
            chain_structures.append(('chain_' + '_'.join(map(str, roads)), roads, float(flow.min() / flow.max()), through))
    frames, structures, summary = {}, [], {}
    for name, candidates in [('balanced_junction', node_structures), ('balanced_continuous_chain', chain_structures)]:
        for label, roads, balance, through in candidates:
            structures.append(dict(pattern=name, structure=label, roads=','.join(map(str, roads)), flow_similarity=balance, through_flow=through))
        rows = []
        for i, times in enumerate(durations):
            matches = [c for c in candidates if all(e in times for e in c[1])]
            if name == 'balanced_continuous_chain':
                matches = [c for c in matches if not any(contained(c[1], other[1]) for other in matches)]
            values = [np.prod([times[e] for e in c[1]]) ** (1 / len(c[1])) for c in matches]
            rows.append(dict(scenario=ids[i], selected=bool(values), joint_duration=float(np.mean(values)) if values else np.nan,
                             advantage=float(y.iloc[i]), structures=';'.join(c[0] for c in matches), structure_count=len(values)))
        frame = pd.DataFrame(rows)
        # Verify every selected scenario and value against the previously accepted plot.
        reference = pd.read_csv(folder / f'reference/{name}_plot_data.csv').set_index('scenario')
        selected = frame[frame.selected].set_index('scenario')
        assert set(selected.index) == set(reference.index), name
        np.testing.assert_allclose(selected.loc[reference.index, ['joint_duration', 'advantage']], reference[['joint_duration', 'advantage']], rtol=0, atol=1e-10)
        frames[name], summary[name] = frame, metrics(frame)
    summary['overall_advantage'] = float(100 * (losses.GA_objective.sum() - losses.RL_objective.sum()) / losses.GA_objective.sum())
    summary['reference_population'] = len(losses)
    summary['verified_files'] = verified
    summary['inference_scope'] = 'Exploratory selected patterns on all 1000 scenarios; original holdout is no longer independent'
    return frames, pd.DataFrame(structures), summary


def verify():
    return dict(profile=PROFILE, verified=True, science=calculate()[2])


def render(output=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frames, structures, summary = calculate()
    output = Path(output) if output else ROOT / config.results_profile(PROFILE).get(
        'output_directory', '.codex/reproductions/advantage_patterns')
    support = output / 'support' / 'advantage_conditions'
    support.mkdir(parents=True, exist_ok=True)
    structures.to_csv(support / 'qualifying_structures.csv', index=False)
    with plt.rc_context({'font.family': 'Arial', 'font.size': 15, 'axes.labelsize': 16, 'xtick.labelsize': 14,
                         'ytick.labelsize': 14, 'legend.fontsize': 12, 'axes.linewidth': 1.05,
                         'legend.frameon': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white'}):
        for number, (name, frame) in enumerate(frames.items(), 1):
            frame.to_csv(support / f'{name}_scenario_scores.csv', index=False)
            d = frame[frame.selected]
            x, y, stat = d.joint_duration.to_numpy(), d.advantage.to_numpy(), summary[name]
            fig, ax = plt.subplots(figsize=(5.5, 6.2))
            fig.subplots_adjust(left=.19, right=.975, bottom=.15, top=.86)
            ax.set_ylim(-22, 37)
            assert y.min() > -22 and y.max() < 37
            ax.scatter(x, y, s=28, color='#006DB6', alpha=.48, edgecolors='none', label='Scenarios', zorder=3)
            xx = np.linspace(x.min(), x.max(), 200)
            lower, upper = trend_band(x, y, xx, seed=20261115 + number)
            ax.fill_between(xx, lower, upper, color='#6B459B', alpha=.16, linewidth=0, zorder=1)
            pd.DataFrame(dict(joint_duration=xx, trend=stat['intercept'] + stat['slope_percentage_points_per_day'] * xx,
                              lower_95=lower, upper_95=upper)).to_csv(support / f'{name}_trend_band.csv', index=False)
            ax.plot(xx, stat['intercept'] + stat['slope_percentage_points_per_day'] * xx, color='#6B459B', lw=2, label='Trend', zorder=4)
            ax.axhline(summary['overall_advantage'], color='#626C77', ls=(0, (4, 3)), lw=1.5, label='Overall advantage', zorder=2)
            ax.axhline(0, color='#333333', lw=1.05, zorder=2)
            ax.set_xlabel('Joint repair duration (days)', labelpad=9)
            ax.set_ylabel('RL improvement over GA (%)', labelpad=9)
            ax.set_yticks([-20, -10, 0, 10, 20, 30])
            ax.margins(x=.06)
            for tick in [-10, 10, 20, 30]:
                ax.axhline(tick, color='#B9BEC4', ls=':', lw=.85, zorder=0)
            annotation = ax.text(.045, .975, f"Pearson r = {stat['pearson']:.3f}\nSlope = +{stat['slope_percentage_points_per_day']:.3f} percentage/day",
                                 transform=ax.transAxes, va='top', ha='left', fontsize=13, color='#333333', linespacing=1.15, zorder=5)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color('#333333')
                spine.set_linewidth(1.05)
            legend = ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.025), ncol=3, handlelength=1.3, handletextpad=.4, columnspacing=.65, borderaxespad=0)
            fig.canvas.draw()
            for artist in [legend, annotation, ax.xaxis.label, ax.yaxis.label]:
                box = artist.get_window_extent(fig.canvas.get_renderer())
                assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height
            fig.savefig(output / f'{number + 4:02d}_{name}.png', dpi=300)
            plt.close(fig)
    write(support / 'statistics.json', summary)
    from src.analysis.topology_comparison import render as render_topology_comparison
    render_topology_comparison(output, frames)
    write(support / 'render_audit.json', dict(source_sha256=digest(Path(__file__)),
          figures={p.name: digest(p) for p in sorted(output.glob('*.png'))},
          all_points_shown=True, ordinary_unweighted_trend=True,
          shading=dict(level=.95, method='pointwise paired-scenario bootstrap percentile', replicates=5000,
                       seeds=[20261116, 20261117], target='mean OLS trend, not individual predictions',
                       threshold_selection_adjusted=False), annotations='Pearson and slope',
          inputs_manifest_sha256=digest(experiment() / 'artifact_manifest.json')))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify', 'render'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify() if args.action == 'verify' else render(args.output), indent=2))


if __name__ == '__main__':
    main()
