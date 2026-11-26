# Constant response choice models

The two models explain frozen endoRL and exoRL choices using the same 52,690 candidate roads in 9,996 decision states from 1,000 scenarios. Refit each model with one demand restoration coefficient shared across all congestion bins. The congestion baseline terms, the linear demand history interaction and the remaining controls stay in the design. The constrained parameterization preserves the archived ridge penalty on the relevant subset of the original parameter space.

The upper rows report the demand restoration and history interaction coefficients in the original measurement units. The lower rows average the predicted probability change when additional demand restoration increases by one percentage point of normal demand for one candidate at a time. The two individual terms and their combined term use the same baseline utilities. The table uses percent notation for probability differences measured in percentage points.

For the estimates and probability contrasts, two-sided Wald tests use a scenario-clustered covariance with the penalized model Hessian. The delta method carries coefficient uncertainty into the average probability contrasts, conditional on the shared reference records. The intervals use a t reference with 999 degrees of freedom. One asterisk denotes p < 0.05 and two denote p < 0.01.

Rebuild the table from the fit and verified archive:

```powershell
python -m src.analysis.response_choice.constant_beta --output C:/work/constant_beta_table
```

Redraw the approved layout directly from the numbers:

```powershell
python -m src.analysis.response_choice.constant_beta --summary data/results/constant_beta_choice_20261124/constant_beta_wald_inference.csv --output C:/work/constant_beta_table
```

`provenance.json` records the source model and manifest, sample sizes, and checksums for the table and the reported values.
