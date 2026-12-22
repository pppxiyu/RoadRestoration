# 1 · What this analysis reproduces

The two figures explain choices made by two frozen policies on identical complete-environment decision states. The response quantity is the additional latent-demand restoration from repairing one candidate road relative to its paired no-repair branch, evaluated using the recorded 14-day consequence definition. It is an explanatory simulation result, not a new input supplied to either RL policy. Congestion is measured before the candidate repair over that road's associated OD pairs.

The retained table contains 1000 scenarios, 9996 intact decision states and 52690 candidate roads. Four original states with 27 candidate rows lack the path-flow information required for the exact OD calculation. They are excluded identically for both agents. The saved five folds separate entire scenarios rather than individual candidates.

# 2 · Statistical calculation

The explanatory model assigns a utility to every candidate road and converts the complete candidate set into probabilities using conditional softmax. Ten congestion intervals have separate response coefficients and baseline utilities. Selected road controls, within-road interactions and response-by-history modifiers (the final model now removes day and uses one linear R-by-global-cumulative-unmet term) are retained. There is no smoothing penalty between congestion intervals.

`features.py` reconstructs the recorded spline bases. `selection.py` reconstructs the previously selected control design. `binned.py` creates the interval-specific design. `solver.py` fits the same ridge-penalized conditional-choice objective with an exact Newton solver. Saved training-fold selections, transformations and penalties are frozen inputs. Reproduction does not repeat variable selection or choose the number of intervals based on the displayed shape.

`deletion.py` removes each information group together with its associated interaction columns, refits the remaining coefficients on the original training fold and evaluates whole held-out choice sets. The plotted value is ablated accuracy minus original accuracy, in percentage points. Accuracy requires a unique maximum on the road selected by the frozen policy. Bars show the five-fold mean. Range lines show the minimum and maximum fold differences, not confidence intervals. Deletions are separate and their effects are not additive.

`probability.py` independently increases one candidate's additional demand restoration by one percentage point while holding its other inputs and all competing alternatives unchanged. It recomputes that candidate's selection probability using its actual history modifiers. The reported change is in probability percentage points. Each congestion interval averages candidate records. The 300 paired scenario bootstrap replicates refit both explanatory models on the same scenario resample and evaluate the same original reference records. Boxes show the interquartile range, whiskers the pointwise 95% interval and diamonds the original estimates. Neither figure establishes a causal effect.

`probability_components.py` reconstructs the three panels from the final fit and the archived coefficients for all 300 paired bootstrap replicates. It expresses the demand response coefficients at the original history scale and uses the combined increment, the congestion term, or the history term in turn. Each panel uses the same baseline utilities. The module checks the combined result against the original stored probability contrast and records the exact plotting inputs.

# 3 · Entrypoints

Run from the repository root with the dependencies in `requirements.txt` installed.

```powershell
python -m src.analysis.results verify decision_response
python -m src.analysis.results render decision_response
python -m src.analysis.response_choice.pipeline refit --output C:/work/response_NEW --workers 8
python -m src.analysis.results prepare decision_response --output C:/work/response_bundle_NEW
```

Verification checks frozen-file hashes, reconstructs all 66 input columns from their source tables, checks scenario-fold separation, reproduces held-out probabilities and accuracy, rebuilds bootstrap box statistics and checks the single-candidate probability contrast against a rebuilt choice design. Refitting repeats all 440 deletion rows and 600 bootstrap model fits, then compares the resulting tables with the accepted results. It writes only to a new directory and stops if that directory already exists.

The immutable inputs are under `outputs/experiments/decision_response/inputs`. Accepted results and bootstrap replicates remain in that experiment's two original analysis folders. Current figures and direct plotting tables are under `outputs/experiments/decision_response/paper_analysis`. These local experiment files remain outside Git under the repository's existing policy. Code, documentation and the profile belong in Git. No production entry point loads Python source from a temporary sandbox or from generated outputs.

The same render command fits the supplementary constant-response choice models and generates the grouped regression table. `constant_beta.py` constrains the ten congestion-specific recovery slopes to a common coefficient while retaining the other columns. For the Wald table, it aggregates score contributions by scenario and applies the resulting covariance to the coefficients and fixed-reference probability contrasts. The accepted table values are in `outputs/deliverable/tables/3/constant_beta_wald_inference.csv`. The retired snapshot and its historical redraw instructions are preserved for consultation in `outputs/archive/result_snapshots/constant_beta_choice_20261124/`. Current calculations do not read that archive.

# 4 · HPC and local source ownership

Local repository source is authoritative. `prepare` copies it into a new bundle with separate `code`, `data`, `logs` and, when run, `results` directories. The bundle records every code and input SHA256. Its verification fails if an existing frozen file has changed. A changed model, source file or input requires a new bundle. The scripts neither merge remote changes back into local source nor update a historical HPC working directory.

On HPC, set `PYTHON` to the recorded compatible environment and run `bash run.sh` inside the new bundle through the appropriate scheduler allocation. The script performs verification and statistical refitting only. It does not train an RL agent or write to simulation caches. `prepare` never submits a job.

The exact historical cache paths and SHA256 values are in the experiment's `remote_inputs.json`. From a prepared bundle's `code` directory, set `ROAD_RESPONSE_EXPERIMENT` to its `data/experiment` directory and run the following read-only audit.

```bash
python -m src.analysis.response_choice.pipeline audit-hpc --output ../logs/hpc_cache_audit.json
```

This audit hashes only listed files. It does not recursively scan, delete, repair or overwrite the historical cache. Missing or changed files produce a failed audit. Small frozen upstream source and policy copies are preserved locally for provenance, while large observation and counterfactual arrays remain on HPC. Historical upstream replay scripts belong to their original frozen runtime and must not be imported into the current application or executed against the original output location.

# 5 · Interpretation limits

Feature deletion measures unique predictive information after refitting an explanatory model. Correlated variables can substitute for deleted information. The probability contrast depends on each model's baseline probabilities as well as its response coefficients. It does not intervene on the RL network itself. The full and simplified policies also differ in recorded training protocols beyond the behavioral environment, so their differences are not a controlled single-mechanism training ablation.

# 6 · Linear-history revision

The current final model has 126 parameters. The original experiment remains immutable. Rebuild the revision with `revise_linear_history --output NEW_DIRECTORY` and `ROAD_RESPONSE_EXPERIMENT` pointing to the original experiment. The saved fold-specific design selections remain fixed; absent history terms are not introduced into a fold. The complete derivation, tables and reproduction steps are in `outputs/experiments/decision_response/paper_analysis/README.md`. The previous HPC bundle is historical and has not been updated by this local revision.
