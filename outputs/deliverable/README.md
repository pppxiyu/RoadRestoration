# Paper results

- [`figures/`](figures/) contains Figures 3–11 in folders `1`–`9`, with data next to each image.
- [`tables/`](tables/) contains Tables 1–3, with data beside each LaTeX table.
- [`source_records/`](source_records/) contains shared source and integrity records, plus an index of headline statistics.

The former `result_data` collection has been distributed among its figures and tables. Identical table-data copies were consolidated; numerical values and accepted images/tables were preserved.

From the repository root, run `python -m src.analysis.core_results --verify-data outputs/deliverable` to check the included data. Full source verification with `--verify` also requires the separately retained experiment and manuscript files.
