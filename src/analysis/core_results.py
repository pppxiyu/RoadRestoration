"""Package the accepted paper's numerical results without running experiments.

Run with --output <new-directory>. Use --verify <existing-directory> to check
the package, its unchanged inputs, and the accepted manuscript artifacts.
No existing output directory is overwritten. Verification keeps the original
provenance hashes and resolves recorded maintenance paths after relocation.
New run records are stored under .codex/verification/core_results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from src.artifact_paths import recorded_path

ROOT = Path(__file__).resolve().parents[2]
PROVENANCE = ROOT / "outputs/source_records"
B = ROOT / "outputs/experiments/behavior_evidence/paper_analysis/support"
F = ROOT / "outputs/experiments/full_rl/paper_analysis/support"
C = ROOT / "outputs/experiments/decision_response/paper_analysis/support"
TABLES = ROOT / "outputs/deliverable/tables"
ADOPTED = ROOT / "outputs/experiments/full_rl/support/adopted_A"
RANKING = ROOT / "outputs/experiments/behavior_ranking/returned/result/report"
TRANSFER = ROOT / "outputs/experiments/behavior_evidence"
EXPECTED_PAPER_SHA = "a790bdca6d0d1e3290360c89487404953fcd95c2abd4582310a432d9e6708ee4"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def snapshot():
    """Read the original acceptance record without resetting its baseline."""
    path = PROVENANCE / "acceptance_record.json"
    return json.loads(path.read_text(encoding="utf-8"))


def data_location(name):
    """Place each exported value with its figure or table; keep shared records together."""
    if name == "README.md":
        return "source_records/accepted_data_readme.md"
    if name == "core_results.csv":
        return "source_records/key_results.csv"
    if name in ("7/summary.csv", "7/scenario_cumulative_losses.csv"):
        return "tables/1/" + name.split("/", 1)[1]
    if name == "9/constant_beta_wald_inference.csv":
        return "tables/3/constant_beta_wald_inference.csv"
    if name.startswith("table_2_sensitivity/"):
        return "tables/2/" + name.split("/", 1)[1]
    group, filename = name.split("/", 1)
    if group not in {str(i) for i in range(1, 10)}:
        raise ValueError("Unknown figure data group: " + name)
    return "figures/" + group + "/data/" + filename


def package_file(output, name, locations, records_dir=None):
    """Resolve data within the package or its explicitly selected source records."""
    output = Path(output).resolve()
    location = locations.get(name, name)
    base = output
    if records_dir is not None and location.startswith("source_records/"):
        base = Path(records_dir).resolve()
        location = location.removeprefix("source_records/")
    path = (base / location).resolve()
    if not path.is_relative_to(base):
        raise ValueError("Package path is outside its directory: " + name)
    return path


class Package:
    def __init__(self, output):
        self.output = Path(output).resolve()
        allowed = (ROOT / "outputs", ROOT / ".codex/reproductions")
        if not any(self.output.is_relative_to(parent) for parent in allowed):
            raise ValueError("Output must be under outputs or .codex/reproductions")
        if self.output.is_relative_to(ROOT / "outputs/archive"):
            raise ValueError("New results cannot be written into the retired archive")
        assert not self.output.exists(), "Refusing to overwrite an existing directory"
        self.output.mkdir(parents=True)
        self.sources = {}
        self.files = {}
        self.checks = []
        self.core = []

    def path(self, name):
        return package_file(self.output, data_location(name), {})

    def source(self, path):
        path = Path(path)
        key = relative(path)
        value = digest(path)
        assert key not in self.sources or self.sources[key]["sha256"] == value, f"Input changed: {key}"
        self.sources[key] = {"sha256": value, "bytes": path.stat().st_size}
        return key

    def read_json(self, path):
        self.source(path)
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    def read_csv(self, path):
        self.source(path)
        return list(csv.DictReader(io.StringIO(Path(path).read_text(encoding="utf-8-sig"))))

    def record(self, dest, inputs, operation, rows=None):
        path = self.path(dest)
        self.files[dest] = {
            "sha256": digest(path), "bytes": path.stat().st_size,
            "sources": [self.source(p) for p in inputs], "operation": operation,
        }
        if rows is not None:
            self.files[dest]["rows"] = rows

    def copy(self, source, dest):
        target = self.path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        count = len(self.read_csv(source)) if target.suffix == ".csv" else None
        self.record(dest, [source], "Byte-for-byte copy", count)
        assert digest(source) == digest(target)

    def csv(self, dest, rows, inputs, operation):
        rows = list(rows)
        assert rows, f"Empty export: {dest}"
        path = self.path(dest)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        self.record(dest, inputs, operation, len(rows))

    def json(self, dest, obj, inputs, operation):
        target = self.path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, obj)
        self.record(dest, inputs, operation)

    def check(self, name, condition, detail):
        if not condition:
            raise AssertionError(f"{name}: {detail}")
        self.checks.append({"check": name, "passed": True, "detail": detail})

    def close(self, name, actual, expected, tolerance=1e-10):
        self.check(name, math.isclose(float(actual), float(expected), rel_tol=tolerance,
                                     abs_tol=tolerance), {"actual": actual, "expected": expected})

    def finding(self, figure, metric, value, unit, population, source):
        self.core.append(dict(paper_item=figure, metric=metric, value=value, unit=unit,
                              population=population, package_source=source))


def build(output, record_dir):
    before = snapshot()
    p = Package(output)
    # Fig. 3: preserve both cached examples and expose the four displayed panels.
    road_source = ROOT / "data/siouxfalls_toy/network/edges.csv"
    network = p.read_csv(road_source)
    free = {tuple(sorted((int(r["u"]), int(r["v"])))): float(r["free_flow_time"]) for r in network}
    p.copy(road_source, "1/road_network.csv")
    panels, daily, roads, case_sources = [], [], [], []
    for old_name, new_name, mode in [("additional_flow", "lower_congestion_case", "flow"),
                                      ("additional_congestion", "higher_congestion_case", "speed")]:
        source = B / "static_networks" / (old_name + ".json")
        case_sources.append(source)
        data = p.read_json(source)
        p.copy(source, f"1/{new_name}.json")
        action = data["actions"]["a"]
        def mean_time(frame):
            return sum(q * t for _, _, q, t in frame["links"]) / sum(q for _, _, q, _ in frame["links"])
        def relative_speed(frame):
            return 100 * sum(q * free[tuple(sorted((u, v)))] / t for u, v, q, t in frame["links"]) / sum(q for _, _, q, _ in frame["links"])
        eligible = []
        for i, (left, right) in enumerate(zip(action["fixed"], action["response"])):
            assert left["day"] == right["day"]
            if left["day"] >= action["completion"]:
                difference = right["total_demand"] - left["total_demand"] if mode == "flow" else mean_time(right) - mean_time(left)
                eligible.append((difference, i))
        _, chosen = max(eligible)
        for setting, label in [("fixed", "exogenous"), ("response", "endogenous")]:
            for i, frame in enumerate(action[setting]):
                row = dict(case=new_name, environment=label, state_id=data["state_id"],
                           restored_road=action["road"], day=frame["day"],
                           total_demand_trips=frame["total_demand"],
                           flow_weighted_link_time_minutes=mean_time(frame),
                           flow_weighted_speed_percent_free_flow=relative_speed(frame))
                daily.append(row)
                if i == chosen:
                    panels.append(row.copy())
                    for road, u, v in data["edges"]:
                        links = [(q, t) for a, b, q, t in frame["links"] if {a, b} == {u, v}]
                        flow = sum(q for q, _ in links)
                        speed = 100 * sum(q * free[tuple(sorted((u, v)))] / t for q, t in links) / flow if flow else ""
                        roads.append(dict(case=new_name, environment=label, day=frame["day"],
                                          road=road, u=u, v=v, flow_trips=flow,
                                          speed_percent_free_flow=speed, selected_road=(road == action["road"])))
        p.check(f"{new_name}: displayed day", action["fixed"][chosen]["day"] == (24 if mode == "flow" else 47), "Same panel selection as the accepted renderer")
    inputs = case_sources + [road_source, ROOT / "src/analysis/render_behavior_cases.py"]
    p.csv("1/displayed_panels.csv", panels, inputs, "Same action a and post-completion maximum-difference day as render_behavior_cases.select; speed is flow-weighted")
    p.csv("1/displayed_road_values.csv", roads, inputs, "Aggregate the two directed links of each displayed undirected road; no simulation")
    p.csv("1/case_daily_totals.csv", daily, inputs, "Extract demand and flow-weighted link metrics from cached action-a trajectories")
    for row in panels:
        key = "total_demand_trips" if row["case"] == "lower_congestion_case" else "flow_weighted_speed_percent_free_flow"
        p.finding("Fig. 3", key, row[key], "trips/day" if key == "total_demand_trips" else "% free-flow speed",
                  f"{row['case']}; {row['environment']}; day {row['day']}", "1/displayed_panels.csv")

    # Fig. 4: the current anchored 467-state analysis, not earlier ranking runs.
    for name in ["sankey.csv", "decision_cost.csv", "state_results.json", "summary.json", "excluded.json"]:
        p.copy(RANKING / name, "2/" + name)
    p.copy(B / "ranking_figure_audit.json", "2/figure_statistics.json")
    cost = p.read_csv(RANKING / "decision_cost.csv")
    audit = p.read_json(B / "ranking_figure_audit.json")
    positive = [float(r["relative_cost_percent"]) for r in cost if float(r["relative_cost_percent"]) > 0]
    p.check("Fig. 4 population", len(cost) == 467 and len(positive) == 152, "467 valid states; 152 positive-cost states")
    for metric, value, unit, population in [
        ("valid_decision_states", len(cost), "states", "1 nonconvergent state excluded from 468"),
        ("positive_decision_cost_states", len(positive), "states", "467 valid states"),
        ("median_positive_relative_cost", float(np.median(positive)), "%", "152 positive-cost states only"),
        ("maximum_relative_cost", max(positive), "%", "467 valid states"),
        ("untied_states_in_ranking_flow", audit["sankey_states"], "states", "355 tied states excluded from 467")]:
        p.finding("Fig. 4", metric, value, unit, population, "2/decision_cost.csv; 2/figure_statistics.json")

    # Fig. 5: extract all 400 observations using the frozen registry.
    registry_path = TRANSFER / "figure_registry.json"
    registry = p.read_json(registry_path)
    summary_path = B / "comparison_round4_both_environments.json"
    transfer_summary = p.read_json(summary_path)
    p.copy(summary_path, "3/comparison_metadata.json")
    observations, transfer_inputs, groups = [], [registry_path, summary_path], []
    labels = {"static": "normal_flow_rule", "dynamic": "accessibility_rule", "ga": "exogenous_genetic_algorithm", "rl": "exoRL"}
    for group, spec in registry["policy_observations"].items():
        method, environment = group.split("_", 1)
        path = TRANSFER / spec["path"]
        rows = []
        if spec["format"] == "csv":
            transfer_inputs.append(path)
            for row in p.read_csv(path):
                rows.append({"scenario": row["scenario"], "time_loss": float(row["time_loss"]),
                             "flow_loss": float(row["flow_loss"]), "cost": float(row["F"])})
        else:
            for file in sorted(path.glob("test_*.json")):
                transfer_inputs.append(file)
                row = p.read_json(file)["result"]
                rows.append({"scenario": row["scenario"], "time_loss": row["time_loss"],
                             "flow_loss": row["flow_loss"], "cost": row["objective"]})
        p.check(f"Fig. 5 {group} population", len(rows) == 50 and len({r['scenario'] for r in rows}) == 50, "50 distinct scenarios")
        original = transfer_summary["summaries"][group]
        for metric, field in [("time_loss", "mean_time_loss"), ("flow_loss", "mean_flow_loss"), ("cost", "mean_system_loss")]:
            p.close(f"Fig. 5 {group} {metric}", np.mean([r[metric] for r in rows]), original[field])
        for row in rows:
            observations.append(dict(group=group, method=labels[method],
                                     environment="exogenous" if environment == "matched" else "endogenous", **row))
        groups.append(dict(group=group, method=labels[method],
                           environment="exogenous" if environment == "matched" else "endogenous",
                           n=original["n"], mean_time_loss=original["mean_time_loss"],
                           mean_demand_loss=original["mean_flow_loss"], mean_system_loss=original["mean_system_loss"],
                           median_system_loss=original["median_system_loss"]))
    p.csv("3/scenario_losses.csv", observations, transfer_inputs, "Extract original result totals; retain all eight method/environment groups; no fitting")
    p.csv("3/method_environment_summary.csv", groups, [summary_path], "Flatten the eight stored summary groups without recomputing their values")
    for row in groups:
        p.finding("Fig. 5", "mean_cumulative_system_loss", row["mean_system_loss"], "cumulative normalized loss",
                  row["method"] + "; " + row["environment"] + "; 50 scenarios", "3/method_environment_summary.csv")

    # Fig. 6: training history, world-level observations and validation selection.
    for name in ["training_log.csv", "outer_rounds.csv"]:
        p.copy(F / "source_data" / name, "4/" + name)
    p.copy(ADOPTED / "base/results/policy_selection.json", "4/base_model_selection.json")
    p.copy(F / "training_plot_audit.json", "4/training_metadata.json")
    episode_source = ADOPTED / "base/log/episode_rewards.json"
    episodes = p.read_json(episode_source)
    worlds = []
    log = {int(r["episode"]): r for r in p.read_csv(F / "source_data/training_log.csv")}
    for episode in episodes:
        current = episode["worlds"]
        p.close(f"training reward episode {episode['episode']}", np.mean([w["cumulative_reward"] for w in current]), log[episode["episode"]]["training_reward"])
        p.close(f"training loss episode {episode['episode']}", np.mean([w["system_loss"] for w in current]), log[episode["episode"]]["training_objective"])
        for world in current:
            worlds.append(dict(episode=episode["episode"], scenario=world["scenario_id"],
                               rollout_seed=world["rollout_seed"], cumulative_reward=world["cumulative_reward"],
                               system_loss=world["system_loss"]))
    p.csv("4/training_world_observations.csv", worlds, [episode_source], "Extract per-world rewards and losses; retain every episode and all eight worlds; no action logs or weights")
    p.check("training population", len(log) == 426 and len(worlds) == 3408, "426 episodes x 8 training worlds")
    p.finding("Fig. 6", "selected_base_episode", 175, "zero-based episode", "validation-selected checkpoint", "4/base_model_selection.json")
    p.finding("Fig. 6", "selected_improvement_round", 3, "round", "validation-selected adopted A", "4/training_metadata.json")

    # Fig. 7: only the four displayed checkpoints; retain every pair and state.
    for source_name, dest_name, expected in [
        ("heldout_action_pairs.csv", "action_pair_values.csv", 4552),
        ("topx_pair_state_accuracy.csv", "scenario_ranking_accuracy.csv", 600),
        ("topx_pair_summary.csv", "ranking_accuracy_summary.csv", 12)]:
        source = F / "source_data" / source_name
        rows = [r for r in p.read_csv(source) if int(r["round"]) in (0, 1, 2, 3)]
        p.check(f"Fig. 7 {dest_name} population", len(rows) == expected, expected)
        p.csv("5/" + dest_name, rows, [source], "Keep rounds 0, 1, 2 and 3 shown in the paper; preserve each retained CSV field verbatim")
    p.copy(F / "action_trend_lines.json", "5/action_value_trend_lines.json")
    p.copy(F / "action_plot_audit.json", "5/action_analysis_metadata.json")
    for r in p.read_csv(F / "source_data/topx_pair_summary.csv"):
        if int(r["round"]) in (0, 3) and int(r["top_x"]) in (6, 9):
            p.finding("Fig. 7", "mean_scenario_pairwise_accuracy", r["accuracy_percent"], "%",
                      f"round {r['round']}; {'all' if r['top_x']=='9' else 'top 6'} candidate pairs; 50 states",
                      "5/ranking_accuracy_summary.csv")

    # Fig. 8: observed/padded trajectories and original aggregation.
    for source_name, dest_name in [
        ("recovery_mechanism_means.csv", "recovery_means.csv"),
        ("recovery_mechanism_percentiles.csv", "recovery_percentiles.csv"),
        ("recovery_mechanism_scenarios.csv", "scenario_recovery_trajectories.csv")]:
        p.copy(F / "source_data" / source_name, "6/" + dest_name)
    p.copy(F / "recovery_trajectory_audit.json", "6/recovery_metadata.json")
    means = p.read_csv(F / "source_data/recovery_mechanism_means.csv")
    for metric, unit in [("demand_gap_percent_normal", "% normal demand"), ("additional_congestion", "minutes")]:
        peak = max(means, key=lambda r: float(r[metric]))
        p.finding("Fig. 8", "peak_" + metric, peak[metric], unit, "mean across 50 scenarios; day " + peak["day"], "6/recovery_means.csv")

    # Fig. 9 and Table 1: totals stay separate from last-observation-padded curves.
    for name in ["scenario_cumulative_losses.csv", "summary.csv"]:
        p.copy(TABLES / "1" / name, "7/" + name)
    daily_source = F / "baseline_comparison_audit.json"
    baseline = p.read_json(daily_source)
    curves = []
    for curve in baseline["curves"]:
        for i, day in enumerate(curve["days"]):
            curves.append(dict(method=curve["method"], metric=curve["metric"], day=day,
                               mean=curve["mean"][i], p10=curve["p10"][i], p90=curve["p90"][i],
                               displayed_in_figure=(curve["method"] in baseline["displayed_methods"])))
    p.csv("7/daily_loss_curves.csv", curves, [daily_source], "Flatten all five methods' three stored daily curves; flag the two methods displayed in Fig. 9")
    p.copy(F / "source_data/baseline_system_loss_scenarios.csv", "7/scenario_daily_system_loss.csv")
    p.json("7/comparison_metadata.json", {k: v for k, v in baseline.items() if k != "curves"}, [daily_source], "Keep original aggregation, weights and source provenance; daily curves exported separately")
    totals = p.read_csv(TABLES / "1/scenario_cumulative_losses.csv")
    summaries = p.read_csv(TABLES / "1/summary.csv")
    p.check("Table 1 population", len(totals) == 250 and len(summaries) == 5, "5 methods x 50 scenarios")
    by_method = {row["Method"]: row for row in summaries}
    for method, summary in by_method.items():
        group = [r for r in totals if r["method"] == method]
        p.check(f"Table 1 {method} scenarios", len(group) == 50, "50 scenarios")
        for metric in ["time_loss", "flow_loss", "cost"]:
            values = [float(r[metric]) for r in group]
            for suffix, actual in [("mean", np.mean(values)), ("p10", np.quantile(values, .1)), ("p90", np.quantile(values, .9))]:
                p.close(f"Table 1 {method} {metric}_{suffix}", actual, summary[f"{metric}_{suffix}"])
            p.finding("Table 1", metric + "_mean", summary[metric + "_mean"], "cumulative normalized loss", method + "; 50 test scenarios", "7/summary.csv")
    for method in ["exoRL", "Genetic algorithm"]:
        value = 100 * (float(by_method[method]["cost_mean"]) - float(by_method["endoRL"]["cost_mean"])) / float(by_method[method]["cost_mean"])
        p.close(f"Table 1 endoRL reduction vs {method}", value, by_method[method]["cost_endoRL_reduction_percent"])
        p.finding("Table 1", "endoRL_system_loss_reduction", by_method[method]["cost_endoRL_reduction_percent"], "% baseline mean", "relative to " + method, "7/summary.csv")

    # Fig. 10: accepted three-pattern comparison, including Circle.
    for name in ["selected_points.csv", "excluded_scenarios.csv", "trend_band.csv", "statistics.json"]:
        p.copy(F / "topology_comparison" / name, "8/" + name)
    topology = p.read_json(F / "topology_comparison/statistics.json")
    points = p.read_csv(F / "topology_comparison/selected_points.csv")
    p.check("Fig. 10 topology counts", dict(Counter(r["family"] for r in points)) == topology["counts"], topology["counts"])
    p.check("Fig. 10 scenarios and points", len(points) == 361 and len({r['scenario'] for r in points}) == 272, "361 pattern points in 272 selected scenarios; 728 other scenarios")
    for metric, unit in [("pearson", "dimensionless"), ("slope", "percentage points/day"),
                         ("selected_mean", "% GA loss"), ("excluded_mean", "% GA loss")]:
        p.finding("Fig. 10", metric, topology[metric], unit, "current Star, Line and Circle comparison", "8/statistics.json")

    # Fig. 11: current two panels, not the superseded three-component summary.
    probability = C / "two_panel_probability"
    for source_name, dest_name in [("congestion_summary.csv", "congestion_preference.csv"),
                                    ("history_summary.csv", "unmet_demand_preference.csv"),
                                    ("provenance.json", "probability_metadata.json")]:
        p.copy(probability / source_name, "9/" + dest_name)
    probability_meta = p.read_json(probability / "provenance.json")
    for name in ["congestion_summary.csv", "history_summary.csv"]:
        p.check("Fig. 11 frozen " + name, digest(probability / name) == probability_meta["sha256"][name], "Matches the accepted two-panel source hash; no refit")
        p.check("Fig. 11 rows " + name, len(p.read_csv(probability / name)) == 20, "2 agents x 10 bins")
    p.copy(TABLES / "3/constant_beta_wald_inference.csv", "9/constant_beta_wald_inference.csv")
    for row in p.read_csv(TABLES / "3/constant_beta_wald_inference.csv"):
        p.finding("Table 3", row["metric"], row["estimate"], "coefficient" if row["metric"] in ("beta", "gamma") else "percentage points",
                  row["agent"] + "; scenario-clustered inference", "9/constant_beta_wald_inference.csv")

    # Table 2: all independent settings; the reference is repeated only in print.
    for name in ["sensitivity_scenario_losses.csv", "sensitivity_summary.csv"]:
        p.copy(TABLES / "2" / name, "table_2_sensitivity/" + name)
    sensitivity = p.read_csv(TABLES / "2/sensitivity_scenario_losses.csv")
    sensitivity_summary = p.read_csv(TABLES / "2/sensitivity_summary.csv")
    p.check("Table 2 population", len(sensitivity) == 2750 and len({r['setting'] for r in sensitivity}) == 11, "11 settings x 5 methods x 50 scenarios")
    for row in sensitivity_summary:
        group = [float(r[row["metric"]]) for r in sensitivity if r["setting"] == row["setting"] and r["method"] == row["method"]]
        p.check(f"Table 2 {row['setting']} {row['method']} population", len(group) == 50, "50 scenarios")
        p.close(f"Table 2 {row['setting']} {row['method']} {row['metric']}", np.mean(group), row["mean"])
    settings = {}
    for row in sensitivity_summary:
        settings.setdefault(row["setting"], dict(setting=row["setting"], parameter=row["parameter"], value=row["value"]))
    p.csv("table_2_sensitivity/settings.csv", settings.values(), [TABLES / "2/sensitivity_summary.csv"], "Extract unique setting, parameter and value; reference has no single varied parameter")
    display = []
    cost_summary = {(r["setting"], r["method"]): r for r in sensitivity_summary if r["metric"] == "cost"}
    for (setting, method), row in cost_summary.items():
        endo = float(cost_summary[(setting, "endoRL")]["mean"])
        excess = 100 * (float(row["mean"]) - endo) / endo
        display.append(dict(setting=setting, method=method, mean_cumulative_system_loss=row["mean"],
                            excess_loss_percent_of_endoRL=excess))
    p.csv("table_2_sensitivity/table_comparison_values.csv", display, [TABLES / "2/sensitivity_summary.csv"], "Compute Table 2's excess relative to endoRL, which uses a different denominator from the legacy reduction_percent column")

    p.csv("core_results.csv", p.core,
          [p.path(r) for r in ["1/displayed_panels.csv", "2/decision_cost.csv", "2/figure_statistics.json", "3/method_environment_summary.csv",
                                  "4/base_model_selection.json", "4/training_metadata.json", "5/ranking_accuracy_summary.csv",
                                  "6/recovery_means.csv", "7/summary.csv", "8/statistics.json", "9/constant_beta_wald_inference.csv"]],
          "Selected exact headline statistics; population and unit retained for every row")
    # Internal package references must survive moving the staging directory.
    internal_prefix = relative(p.output) + "/"
    for metadata in p.files.values():
        metadata["sources"] = ["package:" + s[len(internal_prefix):] if s.startswith(internal_prefix) else s for s in metadata["sources"]]
    p.sources = {k: v for k, v in p.sources.items() if not k.startswith(internal_prefix)}
    p.copy(PROVENANCE / "accepted_data_readme.md", "README.md")
    manifest = {
        "schema": 2, "purpose": "Numerical data underlying the current accepted Results figures and tables",
        "manuscript": "paper/main.tex", "manuscript_sha256": EXPECTED_PAPER_SHA,
        "paper_artifact_manifest": "doc/slides/paper_artifact_manifest.json",
        "coverage": {"figure_directories": {str(i): f"Fig. {i + 2}" for i in range(1, 10)},
                     "tables": {"1": "7", "2": "table_2_sensitivity", "3": "9"}},
        "packaging_script": relative(Path(__file__)), "packaging_script_sha256": digest(__file__),
        "previous_result_data_archive": relative(ROOT / "outputs/archive/result_snapshots"),
        "sources": p.sources, "files": p.files,
        "locations": {name: data_location(name) for name in p.files},
        "scope": "Copies and deterministic extraction of preserved observations; no new experiments, training, fitting or paper edits",
    }
    write_json(p.output / "source_records/accepted_data_manifest.json", manifest)
    write_json(p.output / "source_records/data_locations.json", manifest["locations"])
    write_json(record_dir / "numeric_checks.json", {"passed": True, "count": len(p.checks), "checks": p.checks})
    verify(p.output, before, record_dir)
    print(json.dumps({"output": relative(p.output), "data_files": len(p.files), "source_files": len(p.sources),
                      "numeric_checks": len(p.checks), "headline_rows": len(p.core)}, ensure_ascii=False))


def verify(output, before=None, record_dir=None, data_only=False):
    output = Path(output).resolve()
    legacy = (output / "provenance.json").is_file()
    records_dir = output / "source_records"
    if not legacy and not (records_dir / "accepted_data_manifest.json").is_file():
        if output == (ROOT / "outputs/deliverable").resolve():
            records_dir = PROVENANCE
        if not (records_dir / "accepted_data_manifest.json").is_file():
            raise FileNotFoundError(
                "Verification requires the retained source records, which are not "
                "included in the public repository."
            )
    manifest_path = output / "provenance.json" if legacy else records_dir / "accepted_data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    locations = {} if legacy else manifest.get("locations") or json.loads(
        (records_dir / "data_locations.json").read_text(encoding="utf-8"))
    if not legacy:
        assert set(locations) == set(manifest["files"]), "Incomplete data location map"
    resolve = lambda name: package_file(output, name, locations, None if legacy else records_dir)
    for name, info in manifest["files"].items():
        assert digest(resolve(name)) == info["sha256"], f"Package changed: {name}"
        for source in info["sources"]:
            if source.startswith("package:"):
                assert resolve(source[8:]).is_file(), source
            elif not data_only:
                assert recorded_path(source).is_file(), source
        if not data_only and info["operation"] == "Byte-for-byte copy":
            assert digest(resolve(name)) == digest(recorded_path(info["sources"][0])), name
    if data_only:
        report = {"passed": True, "checked_package_files": len(manifest["files"]),
                  "scope": "Recorded numerical-file integrity only; external experiment sources, manuscript artifacts and training are not checked"}
        if record_dir is not None:
            write_json(record_dir / "package_data_verification.json", report)
        print(json.dumps(report))
        return report
    before = before or json.loads((PROVENANCE / "acceptance_record.json").read_text(encoding="utf-8"))
    assert digest(recorded_path(manifest["packaging_script"], manifest["packaging_script_sha256"])) == manifest["packaging_script_sha256"], "Packaging script changed"
    for name, info in manifest["sources"].items():
        assert digest(recorded_path(name, info["sha256"])) == info["sha256"], f"Source changed: {name}"
    for name, sha in before["protected_artifacts"].items():
        assert digest(recorded_path(name)) == sha, f"Accepted artifact changed: {name}"
    assert digest(recorded_path(manifest["manuscript"])) == manifest["manuscript_sha256"]
    report = {"passed": True, "checked_package_files": len(manifest["files"]),
              "checked_source_files": len(manifest["sources"]),
              "unchanged_accepted_artifacts": len(before["protected_artifacts"]),
              "scope": "File integrity, source identity and preservation of accepted manuscript artifacts"}
    if record_dir is not None:
        write_json(record_dir / "package_verification.json", report)
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--verify", type=Path)
    group.add_argument("--verify-data", type=Path, help="Check numerical file hashes using the retained source records")
    args = parser.parse_args()
    record_dir = ROOT / ".codex/verification/core_results" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    record_dir.mkdir(parents=True, exist_ok=False)
    if args.verify_data:
        verify(args.verify_data, record_dir=record_dir, data_only=True)
    elif args.verify:
        verify(args.verify, record_dir=record_dir)
    else:
        build(args.output, record_dir)
