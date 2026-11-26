"""Explore the 50 frozen full-environment test scenarios without simulation.

Run from the repository root with
    python -m src.analysis.explore_rl_scenario_conditions

The independent analysis record is a scenario, never a day or a repair action.
This archived exploratory study uses historical validation-selected round 2. The
active Results model is A round 3. This historical diagnostic
does not select a new model, alter the Results plan, or search for subgroup cuts.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, spearmanr

from src.analysis.full_daily_data import ROOT, ARCHIVE, load, assert_unchanged


EXPERIMENT = ROOT / "outputs/experiments/n11_poi_hidden6_discovery_response7d_1day_lhs50_s42_0514ff84"
VERIFICATION = ROOT / "outputs/experiments/full_rl_verification_20261106"
OUTPUT = ROOT / "outputs/studies/rl_scenario_conditions"
REPLICATES = 5000
SEED = 20261108
FEATURES = {
    "total_duration": ("总实际维修时长", "days", "scenario_truth"),
    "duration_cv": ("各道路维修时长差异", "population SD / mean", "scenario_truth"),
    "duration_mae": ("维修时长估计的平均绝对误差", "days", "scenario_truth"),
    "severe_count": ("完全阻断的受损道路数", "roads", "scenario_truth"),
    "mean_severity": ("平均损坏等级", "ordinal level", "scenario_truth"),
    "hidden_mean_day": ("隐藏道路的平均发现日", "days", "scenario_truth"),
    "damaged_flow": ("受损道路的灾前流量之和", "link-flow sum", "scenario_truth"),
    "flow_weighted_capacity_loss": ("按灾前流量加权的通行能力损失", "fraction", "scenario_truth"),
    "adjacent_damage_pairs": ("共享节点的受损道路对数", "pairs", "scenario_truth"),
    "flow_weighted_duration": ("按灾前流量加权的维修时长", "days", "scenario_truth"),
    "public_estimated_duration": ("初始公开道路的预计维修总时长", "days", "initially_observable"),
    "public_estimated_severity": ("初始公开道路的平均估计损坏等级", "ordinal level", "initially_observable"),
    "initial_A": ("初始道路损坏导致的自由流延迟", "minutes", "initial_system_state"),
    "initial_B": ("初始实际路网拥堵延迟", "minutes", "initial_system_state"),
    "initial_demand_gap_normal": ("初始需求抑制占正常需求比例", "fraction", "initial_system_state"),
    "initial_unreachable_external_share": ("初始不可达OD的外生需求占比", "fraction", "initial_system_state"),
}
METHODS = ("GA", "accessibility", "flow", "best_baseline")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(archive: Path, relative: str, sources: dict) -> Path:
    manifest_path = archive / "artifact_manifest.json"
    expected = json.loads(manifest_path.read_text(encoding="utf8"))["files"][relative]
    path = archive / relative
    assert sha(path) == expected, path
    sources[path.relative_to(ROOT).as_posix()] = expected
    sources[manifest_path.relative_to(ROOT).as_posix()] = sha(manifest_path)
    return path


def bh(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1)
    return result


def bootstrap_rho(x, y, indices):
    # Rank within each bootstrap sample, including its repeated observations.
    a, b = rankdata(x[indices], axis=1), rankdata(y[indices], axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    result = np.divide((a * b).sum(axis=1), den, out=np.full(len(indices), np.nan), where=den > 0)
    return np.nanquantile(result, [.025, .975]).tolist(), int(np.isfinite(result).sum())


def main():
    saved, daily, abc, _, sources = load(active=False)
    ids = saved["scenarios"]
    scenarios_path = checked(EXPERIMENT, "data/scenarios/test.json", sources)
    selection_path = checked(EXPERIMENT, "data/problem/road_selection.csv", sources)
    edges_path = checked(EXPERIMENT, "data/problem/edges.csv", sources)
    problem_path = checked(EXPERIMENT, "data/problem/public_problem.json", sources)
    requests_path = checked(ARCHIVE, "baseline_requests.json", sources)
    contract_path = checked(VERIFICATION, "action_contract.json", sources)
    scenarios = json.loads(scenarios_path.read_text(encoding="utf8"))
    problem = json.loads(problem_path.read_text(encoding="utf8"))
    requests = json.loads(requests_path.read_text(encoding="utf8"))
    contract = json.loads(contract_path.read_text(encoding="utf8"))
    flow = pd.read_csv(selection_path).set_index("edge_id").normal_two_way_flow
    edges = pd.read_csv(edges_path).set_index("edge_id")
    records = []
    assert sorted(s["scenario_id"] for s in scenarios) == ids
    for scenario in scenarios:
        roads = pd.DataFrame(scenario["roads"]).set_index("edge_id")
        hidden = roads.discovery_day > 0
        assert len(roads) == 11 and hidden.sum() == 6
        assert sorted(roads.index[~hidden]) == problem["public_roads"]
        traffic = flow.loc[roads.index]
        incidence = pd.concat([edges.loc[roads.index, "u"], edges.loc[roads.index, "v"]]).value_counts()
        retained = {int(k): v for k, v in problem["damage_physics"]["capacity_retained"].items()}
        # Severity 3 is removed entirely, not a link with two percent capacity.
        retained[problem["damage_physics"]["removed_at_severity"]] = 0.0
        records.append(dict(
            scenario=scenario["scenario_id"],
            total_duration=roads.true_duration.sum(),
            duration_cv=roads.true_duration.std(ddof=0) / roads.true_duration.mean(),
            duration_mae=abs(roads.true_duration - roads.estimated_duration).mean(),
            severe_count=(roads.true_severity == 3).sum(),
            mean_severity=roads.true_severity.mean(),
            hidden_mean_day=roads.loc[hidden, "discovery_day"].mean(),
            damaged_flow=traffic.sum(),
            flow_weighted_capacity_loss=(traffic * (1 - roads.true_severity.map(retained))).sum() / flow.sum(),
            adjacent_damage_pairs=(incidence * (incidence - 1) / 2).sum(),
            flow_weighted_duration=(traffic * roads.true_duration).sum() / traffic.sum(),
            public_estimated_duration=roads.loc[~hidden, "estimated_duration"].sum(),
            public_estimated_severity=roads.loc[~hidden, "estimated_severity"].mean(),
        ))
    frame = pd.DataFrame(records).set_index("scenario").loc[ids]
    initial = abc[(abc.method == "RL") & (abc.day == 1)].set_index("scenario").loc[ids]
    for column in ["A", "B", "demand_gap_normal", "unreachable_external_share"]:
        frame["initial_" + column] = initial[column]
    reference_initial = daily["RL"].query("day == 1").set_index("scenario").loc[ids]
    for method, data in daily.items():
        # Sum only observed days to the original stopping criterion. Plot padding
        # after recovery is not a new observation and must not enter the loss.
        assert not data.duplicated(["scenario", "day"]).any()
        for _, trajectory in data.groupby("scenario"):
            np.testing.assert_array_equal(trajectory.day, np.arange(1, len(trajectory) + 1))
        initial_method = data.query("day == 1").set_index("scenario").loc[ids]
        assert (initial_method.repaired == 0).all()
        for column in ["cost", "time_loss", "flow_loss", "discovered"]:
            np.testing.assert_allclose(initial_method[column], reference_initial[column], rtol=0, atol=1e-12)
        diag = abc[(abc.method == method) & (abc.day == 1)].set_index("scenario").loc[ids]
        np.testing.assert_allclose(diag[["A", "B", "C", "demand_gap_normal", "unreachable_external_share"]],
                                   initial[["A", "B", "C", "demand_gap_normal", "unreachable_external_share"]],
                                   rtol=0, atol=1e-12)
        frame["loss_" + method] = data.groupby("scenario").cost.sum()
        frame["time_loss_" + method] = data.groupby("scenario").time_loss.sum()
        frame["flow_loss_" + method] = data.groupby("scenario").flow_loss.sum()
        expected = pd.Series({r["scenario"]: r["F"] for r in requests if r["method"] == method}).loc[ids]
        np.testing.assert_allclose(frame["loss_" + method], expected, rtol=0, atol=1e-10)
    frame["loss_best_baseline"] = frame[["loss_" + m for m in METHODS[:3]]].min(axis=1)
    frame["best_baseline_method"] = frame[["loss_" + m for m in METHODS[:3]]].idxmin(axis=1).str.replace("loss_", "")
    for method in METHODS:
        frame["absolute_gain_" + method] = frame["loss_" + method] - frame.loss_RL
        frame["relative_gain_" + method] = 100 * frame["absolute_gain_" + method] / frame["loss_" + method]
    assert len(frame) == 50 and frame.select_dtypes("number").notna().all().all()

    indices = np.random.default_rng(SEED).integers(0, len(frame), (REPLICATES, len(frame)))
    comparisons = []
    for method in METHODS:
        gains = frame["relative_gain_" + method].to_numpy()
        means = gains[indices].mean(axis=1)
        comparisons.append(dict(
            reference=method, mean_reference_loss=float(frame["loss_" + method].mean()),
            mean_rl_loss=float(frame.loss_RL.mean()), mean_relative_gain_pct=float(gains.mean()),
            median_relative_gain_pct=float(np.median(gains)),
            mean_gain_ci_low=float(np.quantile(means, .025)), mean_gain_ci_high=float(np.quantile(means, .975)),
            ratio_of_mean_losses_gain_pct=float(100 * (1 - frame.loss_RL.mean() / frame["loss_" + method].mean())),
            min_relative_gain_pct=float(gains.min()), max_relative_gain_pct=float(gains.max()),
            wins=int((gains > 1e-9).sum()), ties=int((abs(gains) <= 1e-9).sum()),
        ))

    associations = []
    groups = []
    features = []
    for name, (label, unit, available) in FEATURES.items():
        x = frame[name].to_numpy()
        counts = frame[name].value_counts()
        # A rare binary occurrence is described, not promoted into a condition.
        eligible = len(counts) > 1 and not (len(counts) == 2 and counts.min() < 5)
        features.append(dict(feature=name, label=label, unit=unit, availability=available,
                             minimum=float(x.min()), maximum=float(x.max()), unique_values=len(counts),
                             correlation_eligible=eligible,
                             values_and_counts=counts.sort_index().to_dict() if len(counts) <= 12 else None))
        if not eligible:
            continue
        for target in (["loss_RL"] + ["relative_gain_" + method for method in METHODS]
                       + ["absolute_gain_" + method for method in METHODS]):
            y = frame[target].to_numpy()
            rho, pvalue = spearmanr(x, y)
            interval, valid = bootstrap_rho(x, y, indices)
            leave_one_out = [spearmanr(np.delete(x, i), np.delete(y, i)).statistic for i in range(len(x))]
            associations.append(dict(feature=name, label=label, target=target, rho=float(rho),
                                     p_nominal=float(pvalue), ci_low=interval[0], ci_high=interval[1],
                                     valid_bootstraps=valid, loo_rho_min=float(min(leave_one_out)),
                                     loo_rho_max=float(max(leave_one_out))))
        # Descriptive split at the feature median, not a searched best cutoff.
        cutoff = float(np.median(x))
        for side, mask in [("at_or_below_median", x <= cutoff), ("above_median", x > cutoff)]:
            row = dict(feature=name, label=label, cutoff=cutoff, group=side, n=int(mask.sum()))
            for method in METHODS:
                row["mean_relative_gain_" + method] = float(frame.loc[mask, "relative_gain_" + method].mean())
                row["mean_absolute_gain_" + method] = float(frame.loc[mask, "absolute_gain_" + method].mean())
            groups.append(row)
    assoc = pd.DataFrame(associations)
    assoc["fdr_family"] = np.where(
        assoc.target == "loss_RL", "raw_rl_loss",
        np.where(assoc.target.str.startswith("relative_gain_"), "all_relative_gain_comparisons",
                 "absolute_gain_scale_check"))
    for _, idx in assoc.groupby("fdr_family").groups.items():
        assoc.loc[idx, "q_bh"] = bh(assoc.loc[idx, "p_nominal"])

    support = OUTPUT / "support"
    support.mkdir(parents=True, exist_ok=True)
    frame.to_csv(support / "paired_scenario_data.csv", float_format="%.17g")
    pd.DataFrame(comparisons).to_csv(support / "metric_comparison.csv", index=False, float_format="%.17g")
    assoc.to_csv(support / "feature_associations.csv", index=False, float_format="%.17g")
    pd.DataFrame(groups).to_csv(support / "median_split_descriptive.csv", index=False, float_format="%.17g")
    (support / "feature_definitions.json").write_text(json.dumps(features, ensure_ascii=False, indent=2), encoding="utf8")
    summary = dict(
        scenario_count=len(frame), model="Existing full-environment RL, validation-selected round 2",
        model_contract=contract, comparisons=comparisons,
        relative_gain_correlations_bh_below_005=assoc.query("fdr_family == 'all_relative_gain_comparisons' and q_bh < .05").to_dict("records"),
        relative_gain_test_count=int((assoc.fdr_family == "all_relative_gain_comparisons").sum()),
        fixed_settings=dict(n_disrupted=11, public_roads=problem["public_roads"], hidden_roads=6,
                            response_95_days=problem["rules"]["response_95_days"],
                            exogenous_recovery_days=problem["rules"]["recovery_days"],
                            time_weight=.5, flow_weight=.5, network="Sioux Falls"),
        limitations=[
            "Exploration on already-used test scenarios, not an independent confirmatory test.",
            "Truth-based scenario features can explain outcomes retrospectively but are not all available to a decision maker on day zero.",
            "Median splits are descriptive and do not establish operational thresholds.",
            "The best-baseline comparator selects the smallest realized loss separately in each test scenario. It is a hindsight benchmark, not a deployable policy.",
            "Bootstrap resamples paired scenario records. Intervals are exploratory approximations because original severity and duration draws used randomized LHS strata.",
            "Association does not establish a causal effect of changing an environmental parameter.",
            "The new HPC A/B training runs are not used, and no weights or science results are modified.",
        ],
    )
    (support / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    for path in [Path(__file__), ROOT / "src/analysis/full_daily_data.py"]:
        sources[path.relative_to(ROOT).as_posix()] = sha(path)
    assert_unchanged(sources)
    audit = dict(
        command="python -m src.analysis.explore_rl_scenario_conditions", seed=SEED,
        bootstrap_replicates=REPLICATES, bootstrap_unit="paired scenario",
        relative_gain_formula="100 * (reference_loss - RL_loss) / reference_loss",
        cumulative_loss="Sum recorded daily cost through the original recovery stop, without plot padding",
        hypothesis_families=assoc.groupby("fdr_family").size().to_dict(),
        confidence_intervals="Nominal percentile 95% bootstrap intervals, not simultaneous intervals",
        inputs_sha256=sources,
        outputs_sha256={p.relative_to(OUTPUT).as_posix(): sha(p) for p in support.iterdir()
                        if p.is_file() and p.name != "analysis_audit.json"},
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        checks=dict(source_hashes_match=True, four_methods_same_50_scenarios=True,
                    cumulative_losses_match_saved_F=True, initial_network_diagnostics_identical=True,
                    no_day1_repair_completions=True, source_files_unchanged=True),
    )
    (support / "analysis_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf8")
    print(pd.DataFrame(comparisons).round(4).to_string(index=False))
    print("\nRelative-gain correlations, ranked descriptively by absolute rho")
    print(assoc[assoc.fdr_family == "all_relative_gain_comparisons"].assign(abs_rho=lambda d: d.rho.abs())
          .sort_values("abs_rho", ascending=False).head(12).drop(columns="label").to_string(index=False))


if __name__ == "__main__":
    main()
