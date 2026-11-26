# Joint repair duration and the advantage of endoRL over GA

The figure groups 1,000 paired evaluation scenarios by whether they contain at least one qualifying damage pattern.

| Pattern | Qualifying structure | Scenarios |
| --- | --- | ---: |
| Star | A junction has at least two incident roads, all are damaged, and the lowest normal road flow divided by the highest is at least 0.70. | 200 |
| Line | At least three consecutive damaged roads form a simple path. Its lowest normal road flow divided by the highest is at least 0.73, and at least 750 normal trips per day traverse the entire path. A shorter path is omitted if it is contained in a longer qualifying path in the same scenario. | 148 |
| Circle | All roads in a simple cycle are damaged and the lowest normal road flow divided by the highest is at least 0.50. The qualifying cycle in these data uses roads 11, 12, 14 and 29. | 13 |

Normal road flow sums both directions. Joint repair duration is the geometric mean of actual repair times within a structure, averaged arithmetically over qualifying structures of the same type within a scenario. A scenario that matches multiple types contributes a point to each type. There are 361 points from 272 selected scenarios. The other 728 scenarios each contribute one gray point whose horizontal displacement only reduces overlap.

Scenario improvement is 100 × (GA cumulative system loss − endoRL cumulative system loss) / GA cumulative system loss. The dashed lines average the scenario improvement percentages within each group, counting every scenario once. The selected and remaining groups average 3.1531% and 2.5449%, respectively. The solid fit uses ordinary least squares on the 361 points. Its Pearson correlation is 0.332 and its slope is 0.876 percentage points per day. The shaded region gives the pointwise 95% percentile interval for the fitted mean. It uses 5,000 bootstrap resamples of the 272 selected scenarios, preserving all points for each sampled scenario. Selection thresholds are exploratory and are held fixed in the bootstrap.

The CSV files contain the points and the plotted fit and interval. `statistics.json` records the statistics, random seed and input manifest hash. From the repository root, redraw using the saved figure data:

```powershell
python -m src.analysis.topology_comparison --output <directory>
```

With the verified experiment cache stored at the location in `statistics.json`, repeat the selection, fit and rendering:

```powershell
python -m src.analysis.results render advantage_patterns
```
