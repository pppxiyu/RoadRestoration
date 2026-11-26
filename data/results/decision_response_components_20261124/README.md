# Demand restoration and predicted repair choice

This snapshot contains the values for the three panels of `02_demand_response_probability_by_congestion.png`. It uses two conditional choice models fitted to choices by frozen endoRL and exoRL policies on the same candidate roads and decision states.

For each candidate road, increase additional demand restoration by one percentage point of normal demand while holding the other inputs and competitors fixed. Apply the congestion-specific coefficient and the linear history interaction together, or apply each term separately, to the original candidate utility. Recompute the choice probability using the same original utilities as the reference for every contrast. The plotted changes are averaged across candidate roads in each congestion bin. The axis uses percent notation for differences measured in probability percentage points.

The CSV has 60 rows, one for each agent, congestion bin and response component. The box runs from the 25th to the 75th percentile. The whiskers mark the 2.5th and 97.5th percentiles and the diamond marks the original estimate. The percentiles come from 300 paired scenario bootstrap refits. The probability changes for the two individual components need not sum to the combined probability change because the probability transformation is nonlinear.

Redraw from the saved plotting table with the repository dependencies installed:

```powershell
python -m src.analysis.response_choice.probability_components --summary data/results/decision_response_components_20261124/component_summary.csv --output C:/work/response_figure
```

To recompute the plotting table from the preserved final fit and bootstrap coefficients, use `python -m src.analysis.results render decision_response` with the verified experiment archive available. The archive manifest, plotting table and approved PNG hashes are recorded in `provenance.json`.
