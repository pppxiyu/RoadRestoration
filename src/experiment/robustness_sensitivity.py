"""Paired sensitivity tests using the selected Results policies and test cohort."""

import argparse
from concurrent.futures import as_completed
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import runpy

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import networkx as nx
import numpy as np
import pandas as pd
import torch

from src import config
from src.environment.daily import DailyTraffic
from src.environment.daily_history import DemandMemoryObservedEpisode
from src.experiment.daily import _write_json
from src.experiment.daily_ga_nominal import hybrid_order
from src.experiment.rl_execution import ProcessPoolExecutor, install_solver_budget
from src.methods.daily_ga import PriorityPolicy
from src.methods.daily_junction import JunctionEncoder
from src.methods.daily_s2v import DailyQ
from src.problem.daily import build_problem, make_splits


METHODS = ("endoRL", "exoRL", "Genetic algorithm", "Rule-based: normal flow", "Rule-based: accessibility")
METRICS = ("time_loss", "flow_loss", "cost")
SETTINGS = (
    ("reference", "reference", None),
    ("response_5", "response_days", 5),
    ("response_10", "response_days", 10),
    ("recovery_30", "recovery_days", 30),
    ("recovery_40", "recovery_days", 40),
    ("unmet_40", "unmet_floor", 0.4),
    ("unmet_60", "unmet_floor", 0.6),
    ("report_delay_2", "report_delay", 2),
    ("capacity_80", "capacity_multiplier", 0.8),
    ("capacity_120", "capacity_multiplier", 1.2),
    ("report_early_2", "report_delay", -2),
)
TABLE_GROUPS = (
    ("Demand adjustment time (95%)", "5 / 7 / 10 days", ("response_5", "response_10")),
    ("Exogenous demand recovery day", "Day 30 / 35 / 40", ("recovery_30", "recovery_40")),
    ("Minimum sensitivity after unmet demand", "40% / 50% / 60%", ("unmet_40", "unmet_60")),
    ("Timing of later damage reports", "−2 / 0 / +2 days, bounded by days 1 and 14",
     ("report_early_2", "report_delay_2")),
    ("Retained capacity of damaged roads", "80% / 100% / 120% of original setting",
     ("capacity_80", "capacity_120")),
)
INPUT_NAMES = (
    "test.json", "endo.pt", "exo.pt", "endo_protocol.json", "exo_config.json",
    "ga_solution.json", "static_order.json", "dynamic_policy.py", "reference_losses.csv",
    "reference_orders.csv",
)
STATE = None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_hashes(inputs):
    return {name: hashlib.sha256((inputs / name).read_bytes()).hexdigest() for name in INPUT_NAMES}


def checked_scenarios(problem, inputs):
    scenarios = make_splits(problem)["test"]
    if [scenario.record() for scenario in scenarios] != read_json(inputs / "test.json"):
        raise ValueError("Generated test scenarios differ from the saved 50-scenario cohort.")
    return scenarios


def initialize(inputs, setting):
    global STATE
    torch.set_num_threads(1)
    baseline = build_problem(11, 42)
    scenarios = checked_scenarios(baseline, inputs)
    problem = baseline.copy()
    _, parameter, value = setting
    if parameter == "response_days":
        problem["rules"] = replace(baseline["rules"], response_95_days=value)
    if parameter == "recovery_days":
        problem["rules"] = replace(baseline["rules"], recovery_days=value)
    if parameter == "unmet_floor":
        problem["human_response"] = dict(baseline["human_response"], floor=value)
    if parameter == "report_delay":
        last_day = baseline["rules"].discovery_last_day
        scenarios = [
            replace(scenario, roads=tuple(
                replace(road, discovery_day=max(1, min(road.discovery_day + value, last_day)))
                if road.discovery_day else road for road in scenario.roads
            ))
            for scenario in scenarios
        ]
    if parameter == "capacity_multiplier":
        config.CAP_RETAIN = {
            level: fraction * value if level < config.SEVER_SEVERITY else fraction
            for level, fraction in config.CAP_RETAIN.items()
        }
    simulator = DailyTraffic(problem, cache_dir=None)
    # Observations respond to the new environment. Preserve training-era input scaling.
    encoder = JunctionEncoder(baseline, simulator.ctx, simulator.gamma,
                              demand_memory=True, bidirectional=True)
    protocol = read_json(inputs / "endo_protocol.json")
    if json.loads(json.dumps(encoder.specification())) != protocol["feature_schema"]:
        raise ValueError("The endoRL input schema differs from the saved model protocol.")
    networks = {}
    for method, file, hp in (
        ("endoRL", "endo.pt", protocol["base_hp"]),
        ("exoRL", "exo.pt", read_json(inputs / "exo_config.json")["hyperparameters"]),
    ):
        model = DailyQ(encoder, hp)
        model.net.load_state_dict(torch.load(inputs / file, map_location="cpu", weights_only=True), strict=True)
        model.net.eval()
        networks[method] = model

    graph = nx.Graph()
    for road in simulator.ctx["edges"].itertuples(index=False):
        graph.add_edge(int(road.u), int(road.v), weight=float(road.free_flow_time))
    distances = dict(nx.all_pairs_dijkstra_path_length(graph, weight="weight"))
    normal = [distances[o][d] for o, d in simulator.ctx["od_pairs"]]
    dynamic_class = runpy.run_path(str(inputs / "dynamic_policy.py"))["DynamicPolicy"]
    dynamic = dynamic_class(simulator.ctx["edges"], simulator.ctx["od_pairs"], normal)
    static = PriorityPolicy(read_json(inputs / "static_order.json"))
    ga_order = tuple(read_json(inputs / "ga_solution.json")["order"])
    STATE = (scenarios, simulator, encoder, networks, dynamic, static, ga_order)


def evaluate_case(index):
    scenarios, simulator, encoder, networks, dynamic, static, ga_order = STATE
    scenario = scenarios[index]
    rows = []
    for method in METHODS:
        episode = DemandMemoryObservedEpisode(simulator, scenario, "response7d", disconnected_flow="unserved")
        while not episode.finished:
            observation = episode.observation()
            if method in networks:
                state = encoder.encode(observation)
                with torch.no_grad():
                    road = state["roads"][int(networks[method](state).argmax())]
            elif method == "Genetic algorithm":
                road = hybrid_order(observation.candidates, ga_order, simulator.problem["baseline_flow"])[0]
            elif method == "Rule-based: normal flow":
                road = static.choose(observation.candidates)
            else:
                road = dynamic.choose(observation, "accessibility")[0]
            episode.step(road)
        result = episode.result()
        losses = result["time_loss"], result["flow_loss"], result["objective"]
        if not np.isfinite(losses).all() or abs(sum(losses[:2]) / 2 - losses[2]) > 1e-8:
            raise ValueError(f"Invalid loss for {scenario.scenario_id} {method}")
        if sorted(result["order"]) != [item.edge_id for item in scenario.roads]:
            raise ValueError(f"Incomplete repair schedule for {scenario.scenario_id} {method}")
        rows.append(dict(method=method, scenario=scenario.scenario_id, **dict(zip(METRICS, losses)),
                         repair_order="-".join(map(str, result["order"])),
                         recovery_day=result["recovery_day"]))
    return rows


def check_reference(rows, inputs, *, atol=0.002):
    expected = pd.read_csv(inputs / "reference_losses.csv").set_index(["method", "scenario"])
    observed = rows.set_index(["method", "scenario"])
    orders = pd.read_csv(inputs / "reference_orders.csv").set_index(["method", "scenario"])
    saved_orders = orders.loc[observed.index, "repair_order"]
    differences = observed.repair_order.ne(saved_orders)
    if differences[differences].index.get_level_values("method").difference(
            ["Rule-based: accessibility"]).size:
        raise ValueError(f"Reference repair orders differ: {differences[differences].index.tolist()}")
    delta = observed[list(METRICS)] - expected.loc[observed.index, list(METRICS)]
    largest = delta.loc[~differences].abs().max(axis=1).groupby("method").max().to_dict()
    if max(largest.values()) > atol:
        raise ValueError(f"Reference losses differ despite matching repair orders: {largest}")
    order_changes = [dict(method=method, scenario=scenario,
                          original_order=saved_orders.loc[method, scenario],
                          reevaluated_order=observed.loc[(method, scenario), "repair_order"],
                          loss_difference=delta.loc[(method, scenario)].to_dict())
                     for method, scenario in differences[differences].index]
    audit = dict(max_absolute_difference_same_order=largest, accessibility_order_changes=order_changes)
    print(json.dumps(dict(reference_audit=audit)), flush=True)
    return audit


def run(args):
    setting = SETTINGS[args.setting]
    hashes = input_hashes(args.inputs)
    if hashes["endo.pt"] != "08a230df63d6fab7f8e0a77f1f10fa0a5c666b1f2a7ff05c25570bcca3892437":
        raise ValueError("Unexpected endoRL checkpoint.")
    if hashes["exo.pt"] != "5175a4fccad9e38a45ff5effbb24e4b64e143792639fa5d9f274a6fd12757cb0":
        raise ValueError("Unexpected exoRL checkpoint.")
    cases = args.cases if args.cases else range(50)
    if args.workers == 1:
        install_solver_budget()
        initialize(args.inputs, setting)
        rows = [row for case in cases for row in evaluate_case(case)]
    else:
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                 initargs=(args.inputs, setting)) as pool:
            futures = [pool.submit(evaluate_case, case) for case in cases]
            for completed, future in enumerate(as_completed(futures), 1):
                rows.extend(future.result())
                if completed == 1 or completed % 5 == 0:
                    print(f"{setting[0]}: {completed}/{len(cases)} cases", flush=True)
    table = pd.DataFrame(rows).sort_values(["method", "scenario"])
    differences = check_reference(table, args.inputs) if args.setting == 0 else None
    output = args.output / setting[0]
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "scenario_losses.csv", index=False)
    _write_json(output / "complete.json",
                dict(setting=list(setting), cases=len(cases), input_sha256=hashes,
                     reference_audit=differences))


def summarize(args):
    frames = []
    for name, parameter, value in SETTINGS:
        directory = args.output / name
        status = read_json(directory / "complete.json")
        frame = pd.read_csv(directory / "scenario_losses.csv")
        pairs = set(zip(frame.method, frame.scenario))
        if name == "reference":
            reference_pairs = pairs
            reference_hashes = status["input_sha256"]
        if (status["setting"] != [name, parameter, value] or status["cases"] != 50
                or len(pairs) != 250 or len(frame) != 250 or set(frame.method) != set(METHODS)
                or pairs != reference_pairs or status["input_sha256"] != reference_hashes):
            raise ValueError(f"Incomplete setting: {name}")
        frames.append(frame.assign(setting=name))
    records = pd.concat(frames, ignore_index=True)
    write_summary(records, args.delivery)


def write_summary(records, delivery):
    expected_scenarios = {f"test_{i:03d}" for i in range(50)}
    counts = records.groupby(["setting", "method"]).scenario.nunique()
    expected_settings = {name for name, _, _ in SETTINGS}
    if (set(records.setting) != expected_settings or set(records.method) != set(METHODS)
            or set(records.scenario) != expected_scenarios
            or len(counts) != len(SETTINGS) * len(METHODS) or counts.ne(50).any()
            or records.duplicated(["setting", "method", "scenario"]).any()):
        raise ValueError("Expected 50 paired scenarios per setting and method.")
    setting_info = {name: (variable, value) for name, variable, value in SETTINGS}
    summary = []
    for (name, method), group in records.groupby(["setting", "method"], sort=False):
        endo = records.loc[records.setting.eq(name) & records.method.eq("endoRL")]
        for metric in METRICS:
            values = group[metric]
            mean = values.mean()
            p10, p90 = values.quantile([0.1, 0.9])
            reduction = None if method == "endoRL" else 100 * (1 - endo[metric].mean() / mean)
            parameter, value = setting_info[name]
            summary.append(dict(setting=name, parameter=parameter, value=value, method=method, metric=metric,
                                mean=mean, p10=p10, p90=p90, endoRL_reduction_percent=reduction))
    detail = pd.DataFrame(summary)
    delivery.mkdir(parents=True, exist_ok=True)
    detail.to_csv(delivery / "sensitivity_summary.csv", index=False)
    records.to_csv(delivery / "sensitivity_scenario_losses.csv", index=False)

    means = detail.loc[detail.metric.eq("cost")].pivot(index="setting", columns="method", values="mean")
    columns = ("Parameter varied", "Levels evaluated", *METHODS)
    lines = ["# Sensitivity of cumulative system loss", "", "| " + " | ".join(columns) + " |",
             "|---|---|" + "---:|" * len(METHODS)]
    reference = ["Current settings", "", *(f"{means.loc['reference', m]:.3f}" for m in METHODS)]
    lines.append("| " + " | ".join(reference) + " |")
    for label, values, names in TABLE_GROUPS:
        selected = means.loc[["reference", *names]]
        bounds = [f"{selected[m].min():.3f}–{selected[m].max():.3f}" for m in METHODS]
        lines.append("| " + " | ".join((label, values, *bounds)) + " |")
    lines.extend(("", "Cells show the range of mean cumulative system loss across the listed settings, "
                  "including the current setting. Each mean uses the same 50 test scenarios. "
                  "System loss is the average of travel-time loss and demand loss. "
                  "The accompanying CSV reports both component losses, system loss, "
                  "the 10th–90th scenario percentiles, and the percentage reduction with endoRL "
                  "at each individual setting.", ""))
    (delivery / "sensitivity_table.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--setting", type=int, choices=range(len(SETTINGS)), required=True)
    runner.add_argument("--cases", type=int, choices=range(50), nargs="+")
    runner.add_argument("--workers", type=int, default=8)
    runner.add_argument("--inputs", type=Path, required=True)
    runner.add_argument("--output", type=Path, required=True)
    aggregator = commands.add_parser("summarize")
    aggregator.add_argument("--output", type=Path, required=True)
    aggregator.add_argument("--delivery", type=Path, required=True)
    args = parser.parse_args()
    (run if args.command == "run" else summarize)(args)


if __name__ == "__main__":
    main()
