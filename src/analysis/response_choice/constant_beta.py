"""Fit the constant response choice models and render the approved Wald table."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

from . import solver, paths
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logsumexp
from scipy.stats import t

from . import binned

MODEL = paths.BINNED / "fits/bins10_final.pkl"
FIGURE = "02_choice_regression_table.png"
SUPPORT = "constant_beta_choice"
AGENTS = ("complete", "simplified")
LABELS = ("endoRL", "exoRL")
METRICS = ("beta", "gamma", "combined_pp", "beta_only_pp", "history_only_pp")


def restrict(design, scales):
    # This orthonormal embedding keeps the same ridge penalty as the original
    # model when all ten unscaled congestion-bin slopes are equal.
    norm = np.linalg.norm(scales)
    direction = scales / norm
    common = design[:, :10] @ direction
    return np.column_stack((common, design[:, 10:])), norm, direction


def design(frame, model):
    matrix, _ = binned.design(frame, model["reference"], 10, "step", model["fit"])
    return restrict(matrix, model["fit"]["scale"][:10])


def build_full():
    binned.load()
    frame = binned.D.F.DATA
    with MODEL.open("rb") as file:
        model = pickle.load(file)
    assert model["fit"]["linear_history"]
    X, scale, direction = design(frame, model)
    starts = binned.A.starts(frame)
    counts = np.diff(np.r_[starts, len(frame)])
    group = np.repeat(np.arange(len(starts)), counts)
    ranks = np.arange(len(frame)) - starts[group]
    scenarios = pd.Categorical(frame.iloc[starts].scenario, categories=sorted(frame.scenario.unique())).codes
    assert X.shape == (52690, 117) and len(starts) == 9996 and len(set(scenarios)) == 1000
    return dict(
        X=X, scale=scale, direction=direction, model=model, starts=starts, group=group,
        ranks=ranks, max_choices=counts.max(), scenarios=scenarios,
        history=frame.global_cumulative_unmet.to_numpy(),
        labels={a: frame[a + "_label"].to_numpy() for a in AGENTS},
    )


def summaries(data, w):
    fit = data["model"]["fit"]
    gamma = w[-1] / fit["history_scale"]
    beta = w[0] / data["scale"] - gamma * fit["history_mean"]
    history_term = gamma * data["history"]
    group, ranks = data["group"], data["ranks"]
    utility = data["X"] @ w
    padded = np.full((len(data["starts"]), data["max_choices"]), -np.inf)
    padded[group, ranks] = utility
    other = np.empty(len(utility))
    for rank in range(data["max_choices"]):
        mask = ranks == rank
        values = padded.copy()
        values[:, rank] = -np.inf
        other[mask] = logsumexp(values, axis=1)[group[mask]]
    log_odds = utility - other
    increments = np.column_stack((beta + history_term, np.full(len(log_odds), beta), history_term))
    change = 100 * (expit(log_odds[:, None] + increments) - expit(log_odds[:, None]))
    return np.r_[beta, gamma, change.mean(axis=0)]


def full_fit(data):
    coefficients, gradients, estimates = [], [], []
    for agent in AGENTS:
        former = data["model"][agent]["coef"]
        starting_point = np.r_[former[:10] @ data["direction"], former[10:]]
        w, diagnostic = solver.optimize(
            data["X"], data["labels"][agent], data["starts"], data["model"]["lam"],
            warm=starting_point,
        )
        coefficients.append(w)
        gradients.append(diagnostic["gradient_max"])
        estimates.append(summaries(data, w))
    return np.array(coefficients), np.array(gradients), np.array(estimates)


def calculate():
    data = build_full()
    fitted, gradients, points = full_fit(data)
    X, starts, group, ranks = (data[k] for k in ("X", "starts", "group", "ranks"))
    scenario = data["scenarios"]
    clusters = np.unique(scenario).size
    dimension = X.shape[1]
    fit = data["model"]["fit"]
    penalty = data["model"]["lam"]
    quantile = t.ppf(.975, clusters - 1)
    rows = []

    for agent_i, agent in enumerate(AGENTS):
        w = fitted[agent_i]
        u = X @ w
        padded_u = np.full((len(starts), data["max_choices"]), -np.inf)
        padded_u[group, ranks] = u
        padded_X = np.zeros((len(starts), data["max_choices"], dimension))
        padded_X[group, ranks] = X
        p = np.exp(u - logsumexp(padded_u, axis=1)[group])

        # The bread is the penalized Hessian; the meat uses independent scenario
        # sums of the choice-set likelihood scores.
        mean_X = np.add.reduceat(p[:, None] * X, starts, axis=0)
        hessian = X.T @ (p[:, None] * X) - mean_X.T @ mean_X + penalty * np.eye(dimension)
        scores_by_state = np.add.reduceat((data["labels"][agent] - p)[:, None] * X, starts, axis=0)
        np.testing.assert_allclose(scores_by_state.sum(axis=0), penalty * w, atol=1e-5)
        scores_by_scenario = np.zeros((clusters, dimension))
        np.add.at(scores_by_scenario, scenario, scores_by_state)
        scores_by_scenario -= scores_by_scenario.mean(axis=0)
        adjusted_scores = cho_solve(cho_factor(hessian), scores_by_scenario.T)
        covariance = clusters / (clusters - 1) * (adjusted_scores @ adjusted_scores.T)

        jacobian = np.zeros((5, dimension))
        jacobian[0, 0] = 1 / data["scale"]
        jacobian[0, -1] = -fit["history_mean"] / fit["history_scale"]
        jacobian[1, -1] = 1 / fit["history_scale"]
        beta, gamma = points[agent_i, :2]
        H = data["history"]
        log_odds = np.empty(len(u))
        log_odds_grad = np.empty_like(X)
        for rank in range(data["max_choices"]):
            take = ranks == rank
            alternative = padded_u.copy()
            alternative[:, rank] = -np.inf
            relevant = group[take]
            alt_u = alternative[relevant]
            alt_logsum = logsumexp(alt_u, axis=1)
            weights = np.exp(alt_u - alt_logsum[:, None])
            log_odds[take] = u[take] - alt_logsum
            log_odds_grad[take] = X[take] - np.einsum("ij,ijk->ik", weights, padded_X[relevant])

        for index, (shift, uses_beta, uses_history) in enumerate([
            (beta + gamma * H, True, True),
            (beta, True, False),
            (gamma * H, False, True),
        ], start=2):
            updated = expit(log_odds + shift)
            adjusted = updated * (1 - updated)
            baseline = p * (1 - p)
            jacobian[index] = 100 * ((adjusted - baseline) @ log_odds_grad) / len(p)
            if uses_beta:
                jacobian[index] += 100 * adjusted.mean() * jacobian[0]
            if uses_history:
                jacobian[index] += 100 * (adjusted * H).mean() * jacobian[1]
            np.testing.assert_allclose(100 * (updated - p).mean(), points[agent_i, index], atol=1e-9)

        se = np.sqrt(np.einsum("ij,jk,ik->i", jacobian, covariance, jacobian))
        assert np.isfinite(se).all() and np.all(se > 0)
        for metric, estimate, standard_error in zip(METRICS, points[agent_i], se, strict=True):
            statistic = estimate / standard_error
            rows.append(dict(agent=LABELS[agent_i], metric=metric, estimate=estimate,
                             lower_95=estimate - quantile * standard_error,
                             upper_95=estimate + quantile * standard_error,
                             robust_se=standard_error, t_wald=statistic, df=clusters - 1,
                             p_wald=2 * t.sf(abs(statistic), clusters - 1)))
    diagnostics = dict(scenarios=clusters, states=len(starts), candidates=len(X),
                       parameters_per_agent=dimension, maximum_gradient=float(gradients.max()))
    return pd.DataFrame(rows), diagnostics


def draw(summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = summary.set_index(["agent", "metric"])
    agents = ("endoRL", "exoRL")
    with plt.rc_context({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 10.2}):
        def cells(agent, metric, digits):
            row = data.loc[(agent, metric)]
            value, lo, hi = [
                f"{round(float(row[key]), digits) or 0.0:.{digits}f}".replace("-", "−")
                for key in ("estimate", "lower_95", "upper_95")
            ]
            stars = "**" if row.p_wald < .01 else "*" if row.p_wald < .05 else ""
            if stars:
                value += rf"$^{{{stars}}}$"
            if row.p_wald < .001:
                significand, exponent = f"{row.p_wald:.2e}".split("e")
                p = rf"${significand}\times10^{{{int(exponent)}}}$"
            else:
                p = f"{row.p_wald:.3f}"
            return [value, f"[{lo}, {hi}]", p]


        rows = [
            ("Coefficients", None, None),
            (r"$\beta$", "beta", 3),
            (r"$\gamma$", "gamma", 4),
            ("Mean change in repair choice probability (%)", None, None),
            (r"$\beta + \gamma H$", "combined_pp", 2),
            (r"$\beta$", "beta_only_pp", 2),
            (r"$\gamma H$", "history_only_pp", 2),
        ]
        fig = plt.figure(figsize=(7.35, 2.65), dpi=144, facecolor="white")
        ax = fig.add_axes((.012, .021, .976, .958))
        ax.axis("off")


        def txt(value, *, align="center", bold=False):
            return ax.text(.5, .5, value, ha=align, va="center", fontsize=10.2,
                           fontweight="bold" if bold else "normal", color="black")


        group_titles = [txt(f"{agent} agent", bold=True) for agent in agents]
        display = [group_titles, [
            txt("Term", align="left", bold=True),
            *[txt(label) for label in ("Estimate", "95% CI", r"$p$ value") * 2],
        ]]
        for term, metric, digits in rows:
            line = [txt(term, align="left", bold=metric is None)]
            if metric is not None:
                line.extend(txt(value) for agent in agents for value in cells(agent, metric, digits))
            display.append(line)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px_to_pt = 72 / fig.dpi
        heights = [max(text.get_window_extent(renderer).height for text in row)*px_to_pt for row in display]
        widths = [max(row[j].get_window_extent(renderer).width*px_to_pt for row in display if len(row) == 7)
                  for j in range(7)]
        for j in range(1,4):
            widths[j] = widths[j+3] = max(widths[j], widths[j+3])
        gaps_x = [22.0, 5.5, 5.5, 25.0, 5.5, 5.5]
        padding_x = 4.0
        edges = [padding_x]
        for j,width in enumerate(widths):
            edges.append(edges[-1]+width+(gaps_x[j] if j < len(gaps_x) else 0))
        table_width = edges[-1] + padding_x
        centers = [start + width/2 for start,width in zip(edges[:-1],widths,strict=True)]

        gaps_y = [4.5, 6.0, 4.5, 4.5, 8.0, 4.5, 4.5, 4.5]
        padding_y = 3.5
        table_height = sum(heights) + sum(gaps_y) + 2*padding_y
        fig.set_size_inches(table_width/72/.976, table_height/72/.958)
        ax.set(xlim=(0,table_width), ylim=(table_height,0))
        for start,title in zip((1,4),group_titles,strict=True):
            stop = start+2
            title.set_x((edges[start]+edges[stop]+widths[stop])/2)
        cursor = padding_y
        for i,(height,row) in enumerate(zip(heights,display,strict=True)):
            for j,text in enumerate(row):
                text.set_y(cursor+height/2)
                if i != 0:
                    text.set_x(padding_x if j == 0 else centers[j])
            cursor += height + (gaps_y[i] if i < len(gaps_y) else 0)
        separator = padding_y+heights[0]+gaps_y[0]+heights[1]+gaps_y[1]/2
        ax.hlines([0,separator,table_height], 0,table_width, colors="black", linewidths=[.9,.55,.9],clip_on=False)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for row in display:
            boxes = [t.get_window_extent(renderer) for t in row]
            assert all(a.x1+8 < b.x0 for a,b in zip(boxes,boxes[1:]))
            assert all(fig.bbox.contains(*box.p0) and fig.bbox.contains(*box.p1) for box in boxes)
        fig.savefig(destination,dpi=400)
        plt.close(fig)



def render(output, summary_path=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if summary_path is not None:
        draw(pd.read_csv(summary_path), output / FIGURE)
        return

    estimates, info = calculate()
    support = output / "support" / SUPPORT
    support.mkdir(parents=True, exist_ok=True)
    table = support / "constant_beta_wald_inference.csv"
    estimates.to_csv(table, index=False)
    draw(pd.read_csv(table), output / FIGURE)
    files = [MODEL, paths.EXPERIMENT / "dependency_manifest.json", table, output / FIGURE]
    info.update(
        experiment=paths.EXPERIMENT.name,
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        interval="Two-sided Wald interval with scenario-clustered standard errors.",
        probability_contrast="Common reference candidates, increase added demand restoration by 1 percentage point.",
    )
    (support / "provenance.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Redraw the table from its saved summary CSV.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.summary is None:
        from .pipeline import verify
        verify(deep=False)
    render(args.output, args.summary)


if __name__ == "__main__":
    main()
