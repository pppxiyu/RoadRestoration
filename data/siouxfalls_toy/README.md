# Sioux Falls inputs and road damage scenarios

This is the single handoff document for this folder. It combines the former
README and TECHNICAL_NOTE, distinguishes paper inputs from early examples, and
records where an AI should look before reproducing results. The directory name
`siouxfalls_toy` is historical. The network and behavioral inputs remain in use.

## Contents and ownership

| Path | Contents and use |
|---|---|
| `raw/` | Four original Sioux Falls TNTP files. Preserve their bytes. |
| `network/nodes.csv` | 24 nodes, with `node_id, x, y`. |
| `network/edges.csv` | 38 undirected road segments derived from 76 directed links. Fields are `edge_id, u, v, capacity, length, free_flow_time, bpr_alpha, bpr_beta, road_class`. |
| `network/od_pairs.csv` | 528 positive origin-destination flows, totaling 360,600 in the supplied benchmark. Fields are `od_id, origin, destination, h0`. |
| `poi/` | Preserved OpenStreetMap functional-feature JSON and city-boundary GeoJSON. `src/environment/poi_function_maps.py` reads these geographic sources. |
| `behavior/destination_poi_counts.csv` | Destination counts for health, industrial, public, commercial and leisure POIs. `src/environment/poi_response.py` uses them to weight destination functions, not as observed trip-purpose shares. |
| `behavior/gravity_model.json` | Frozen calibrated demand-model parameters, diagnostics and input hashes. `src/environment/gravity_model.py` checks the model version, fit settings and network-input hashes before use. This is a derived input to simulation. Do not refit it during folder maintenance. |
| `road_damage_scenarios/paper_main_comparison_50_test_scenarios.json` | Exact copy of the adopted paper model's 50 frozen test scenarios, each containing 11 damaged roads. |
| `road_damage_scenarios/historical_examples/` | Ten early fixed-road CSV examples. Their names describe the selection method and number of damaged roads. These are not the current paper's test scenarios. |
| `build_network_and_damage_example.py` | Historical parser and eight-road-example builder, formerly `make_instance.py`. It requires an explicit new output directory and does not overwrite these inputs. |

`src/problem/io.py` loads the three network CSVs. The current daily problem in
`src/problem/daily.py` defines public roads and samples hidden roads, severities,
restoration durations and discovery dates. It does not read the historical
fixed-road CSVs. Saved experiment scenarios, rather than a new draw using today's
defaults, are the authority for replaying a published experiment.

## Paper sample and reproducibility

The clearly named paper JSON contains the original records without conversion or
reserialization. Each record has a `scenario_id` and a `roads` list. Each road has
an `edge_id`, estimated and true severity, estimated and true duration, and
`discovery_day`. Durations and discovery dates in this daily experiment are in
days. Day zero identifies initially public damage. The environment can use the
true values, while a policy must only receive the information available on its
decision day.

The adopted experiment uses 11 damaged roads, with five initially public roads
`[10, 14, 25, 31, 32]` and six initially hidden roads. The copied sample is
`test_000` through `test_049`. It belongs to the adopted A policy under
`finalized_poi_public50_floor_20261108`. It is a test sample, not a training pool.

The source directory, relative to the repository root, is:

```text
outputs/experiments/full_rl/support/returned/results/experiments/
  n11_finalized_poi_public50_floor_20261108_discovery_response7d_1day_lhs50_s42_bf108113/data/
```

The two displayed lines form one continuous path. The source file is
`scenarios/test.json`; adjacent `problem/public_problem.json` records its frozen
rules. Its SHA-256, also verified against the preserved server archive, is
`d399438820e866fe5c0e21ebfdeaaa4e7aa065f628953bf67f8c137f1bf039ed`.

This copy is a convenient entry point. Existing reproduction commands continue
to use the unchanged frozen experiment sources. The paper also contains analyses
with independent samples. Do not replace them with these 50 scenarios:

- The 100-world action-ranking analysis and selected congestion/unmet-demand
  cases are preserved under `outputs/experiments/behavior_ranking` and
  the associated `behavior_congestion` and `behavior_latent` experiments.
- The 1,000-scenario topology and choice analyses retain their own inputs under
  `outputs/experiments/topology` and `decision_response`.
- Training data, validation data, checkpoints, source versions and sensitivity
  settings remain with their experiments. `src/results_profiles.json` identifies
  the adopted sources. Archived server files can be read without SSH through
  `src.experiment.remote_archive` using their original paths.

Use `python -m src.analysis.paper_results verify` to check the saved paper
artifacts and table statistics, and `python -m src.analysis.results verify all`
to check the registered experiment inputs. These checks are not full retraining
or a claim that every simulation has been rerun.

## Historical damage examples and former names

All ten CSVs retain their original bytes and columns
`edge_id, u, v, road_class, severity, level_id`. They describe fixed damaged-road
sets, not complete daily scenarios with discovery dates and true durations.

| Former file under `instances/` | Current file under `road_damage_scenarios/historical_examples/` |
|---|---|
| `disrupted_segments.csv` | `initial_example_8_damaged_roads.csv` |
| `disrupted_segments_oracle3.csv` | `traffic_flow_selection_3_damaged_roads.csv` |
| `disrupted_segments_oracle4.csv` | `traffic_flow_selection_4_damaged_roads.csv` |
| `disrupted_segments_oracle5.csv` | `traffic_flow_selection_5_damaged_roads.csv` |
| `disrupted_segments_oracle6.csv` | `traffic_flow_selection_6_damaged_roads.csv` |
| `disrupted_segments_oracle11.csv` | `traffic_flow_selection_11_damaged_roads.csv` |
| `disrupted_segments_oracle13.csv` | `traffic_flow_selection_13_damaged_roads.csv` |
| `disrupted_segments_oracle17.csv` | `traffic_flow_selection_17_damaged_roads.csv` |
| `disrupted_segments_oracle19.csv` | `traffic_flow_selection_19_damaged_roads.csv` |
| `disrupted_segments_oracle23.csv` | `traffic_flow_selection_23_damaged_roads.csv` |

The original eight-road example uses seed 42. It first selects one road from each
road class, then draws the remaining roads, with three severity-1, three
severity-2 and two severity-3 assignments. The preserved result is:

| Road ID | Endpoints | Class | Severity |
|---|---|---|---|
| 3 | 2–6 | local | 1 |
| 7 | 4–11 | local | 2 |
| 15 | 9–10 | highway | 1 |
| 17 | 10–15 | highway | 3 |
| 27 | 15–22 | major | 3 |
| 31 | 18–20 | highway | 2 |
| 34 | 20–22 | major | 1 |
| 35 | 21–22 | major | 2 |

The traffic-flow examples come from the retired selection procedure in
`src/problem/instance.py`. It ranks roads by baseline two-way UE flow. The two
highest-flow selections receive severity 3. Smaller examples spread remaining
selections through the ranking and alternate severity 2 and 1. For 16 or more
roads, the historical procedure instead uses the upper part of the ranking,
widening it when needed, with a 2:1 severity-2/severity-1 pattern. The retired
entry point remains blocked. Current reference code locates these preserved
files through `historical_flow_damage_path` in `src/problem/io.py`.

## Network construction and source provenance

The original download record identifies Transportation Networks for Research,
`bstabler/TransportationNetworks`, folder `SiouxFalls`, commit
`d1639b4ef218c17928ba573e806ddf8ba5e7ae6d`, accessed on 2026-06-17.
It records academic-research use with source citation. This is the historical
provenance statement, not a newly verified license assessment. The retained
citation is Transportation Networks for Research Core Team, *Transportation
Networks for Research*, https://github.com/bstabler/TransportationNetworks,
accessed June 17, 2026.

`SiouxFalls_net.tntp` supplies topology, capacity, length, free-flow time and BPR
parameters. The parser combines the two directions into one undirected segment.
`SiouxFalls_node.tntp` supplies coordinates, and `SiouxFalls_trips.tntp` supplies
the OD matrix. Only positive demand entries are included in `od_pairs.csv`.

Road classes are inferred, not supplied functional classes. Capacity tertiles
use cut points 5,017 and 10,000: 13 local roads below 5,017, 11 major roads from
5,017 up to but excluding 10,000, and 14 highway roads at or above 10,000. The
observed capacity ranges are approximately 4,824–5,003, 5,046–9,599 and
10,000–25,900, respectively.

`SiouxFalls_flow.tntp` supplies a reference UE solution used by the solver's
self-check. Its `Volume` and `Cost` are assignment outputs. They are different
from the fixed `capacity` and `free_flow_time` inputs. BPR link travel time is
`free_flow_time * (1 + alpha * (volume / capacity)**beta)`. The old technical note
records a reference Beckmann objective of approximately 4,231,335, with 42.31
being the same value scaled by 100,000.

The source OD file does not declare a time unit. The old note's hourly convention
and proposed three-hour steps belong to the early model and must not override
the daily experiment's saved configuration. Keep the supplied numbers unchanged
and obtain time interpretation and normalization from the experiment being
reproduced.

## Safe reconstruction and change history

For an isolated reconstruction of the network and original eight-road example,
run from the repository root with a destination that does not exist:

```text
python data/siouxfalls_toy/build_network_and_damage_example.py --output .codex/reproductions/sioux_falls_input_example
```

This builder does not produce paper test scenarios, fit the demand model or train
the RL agent. Its figures go under the new output directory. Previously generated
source figures remain at `outputs/studies/problem_setting/source_figures/`.

The 2026-12-21 cleanup merged the two explanatory documents into this one,
renamed the damage examples, copied the frozen paper test sample, updated live
path references and moved empty directories into the maintenance archive.
The original empty `data/` and the emptied `instances/` are preserved under
`empty_folders/` in that archive because directory deletion was blocked by the
automatic safety check. No empty folders remain in this data directory.
Frozen experiment records retain
their historical paths and source code. Do not rewrite their hashes or manifests
to make them look current.

Original documents, original code, a full folder snapshot, the path mapping and
verification results are preserved under
`.codex/maintenance/siouxfalls_data_cleanup_20261221/`. In particular,
`before/data/siouxfalls_toy/` preserves the former README, TECHNICAL_NOTE, builder
and all original input files. The earlier October data snapshot remains in
`outputs/archive/legacy/data_before_modular_reorg_20261006/siouxfalls_toy/`.
