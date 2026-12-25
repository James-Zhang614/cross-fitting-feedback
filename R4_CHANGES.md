# Fourth-round update of the replication archive

Unzip over the repository root: every file keeps its path. Then replace `manuscript.pdf` by the R4 manuscript.

New programs (`replication/code/`): `one_residual.py` (Table 3), `mlexp2.py` (Section 6.9, Table 15), `summarize2.py` (summaries for Tables 15, 17 and 18),
`paper_numbers.py` (every number the R4 text and tables quote, written to `results/paper_numbers.txt`), `exp08_r4.sh` (the commands that were run).

Changed programs: `mlexp.py` (one added mode, `decomp`: fresh-data training for the alternative labels as well; three lines), `unstable_selector.py` (added `true_sd_sizes`:
size of the test that divides by the true standard deviation; all earlier output is unchanged), `figures/make_figures.py` (legend and axis wording of Figure 5 as printed in the manuscript).

New results (`replication/results/`): `one_residual.csv`, `compare.csv`, `compare_pairs.csv`, `decomposition.csv`, `decomposition_average.csv`, the two `_6000` files (first 6,000 draws, those of Table 4),
`real_splits.csv` (estimates by partition from the rerun of the real regressions), `environment.json`, `paper_numbers.txt`.

Rerun and unchanged: `real_data.csv`, `real_data_sets.csv`, `real_shape.csv` and `data/real.csv` are byte-identical to the archived files; `unstable_selector.json` has the earlier content plus the key `true_sd`.

Both README files are updated. The raw output of the new simulations (`out/*.npz`) is not included.
