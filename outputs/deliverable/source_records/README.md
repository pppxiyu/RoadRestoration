# Source and integrity records

These records identify where the accepted numerical data came from and how to check it.

| File | Purpose |
|---|---|
| `accepted_data_manifest.json` | Frozen original data hashes, source hashes, and extraction operations. |
| `data_locations.json` | Maps each original data identifier to its current figure/table location. |
| `key_results.csv` | Original headline-statistics index. Its `package_source` fields use the identifiers in `data_locations.json`. |
| `acceptance_record.json` | Original checksums of accepted manuscript and display artifacts. |
| `original_packaging_script.py` | Unchanged historical extraction code, retained for source identification. |
| `accepted_data_readme.md` | Unchanged original explanation of units, populations, and statistical conventions. Its old paths describe the earlier layout. |

Use the maintained `src.analysis.core_results` module, not the historical script, for verification or extraction. `--verify-data outputs/deliverable` checks included numerical data. Full `--verify` and `--output NEW_DIRECTORY` require retained experiment inputs and manuscript artifacts that are not published here.

The frozen records have not been rewritten to hide earlier paths. `src/artifact_locations.json` resolves historical repository paths. A new extraction writes a mapped layout matching the current figure/table organization.
