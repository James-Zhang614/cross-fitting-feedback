# Who Trains Whom? Replication package

Code and results for "Who Trains Whom? Inference with Cross-Fitted Regression Weights".

## What is here

| Path | Content |
|---|---|
| `code/cfbins.c`, `cfbins.py`, `reduce.py` | Monte Carlo engine for binned variance weights (C, called from Python), training designs, summaries with paired Monte Carlo errors |
| `code/mlw.c`, `learners.py` | Trees, random forest, neural network, lasso, elastic net and sandwich boosting in C; kernel ridge regression and the call to the official XGBoost library in Python |
| `code/dgp.py`, `mlexp.py` | Data generating processes, and the program that runs all training designs and labels on the same simulated data |
| `code/realdata.py`, `shape.py` | The eight real regressions; change of the residual distribution with the covariates |
| `code/independent.py` | Second implementation of the main comparison that shares no code with the first |
| `code/check_identities.py` | Separate check of Theorems 1 and 2 |
| `code/tests.py` | Quick checks: learners against scikit-learn, exact identities, agreement of the simulation programs |
| `figures/make_figures.py`, `data/` | Draws Figures 2 to 5 from small CSV files that `tables.py` writes from `results/` |
| `code/summarize.py`, `tables.py`, `paper_tables.py` | Turn the raw output into the CSV files in `results/`, print compact views, and print the paper's tables |
| `results/` | Archived summaries in CSV, text and JSON |

## Which program makes what

| Paper | Program | Results |
|---|---|---|
| Table 1 | `labels.py` | `labels.csv` |
| Table 2, Section 6.1 | `exp01_pilot.py` | `pilot.csv`, `pilot_differences.csv` |
| Table 3, Section 6.2 | `one_residual.py` | `one_residual.csv` |
| Figure 2, Table 7 | `exp02_regime.py` | `growing_sample.csv` |
| Figure 3, Table 8 | `exp03_grid.py` | `ledger.csv` |
| Table 4 | `exp04_learners.sh main` and `more` | `learners.csv`, `learner_differences.csv`, `learner_averages.csv` |
| Figure 4, Section 6.6 | `exp04_learners.sh path`, `recip`, `pilot` | `learners.csv` (tags `leaf*`, `rounds*`, `recip*`) |
| Table 5, Section 6.7 | `exp04_learners.sh signs`, `tails`, `small`, `grow`, `growmore`, `high`, `pilot`; `exp06_real.sh sims` | `learner_averages.csv`, `learners.csv` |
| Table 6, Table 13, Figure 5, Section 7 | `exp06_real.sh data`, `shape.py`, `paper_numbers.py real` | `real_data_sets.csv`, `real_data.csv`, `real_splits.csv`, `real_shape.csv` |
| Section 5.3, precision of the correction | `exp04_learners.sh corr`, `exp05_checks.py` | `learners.csv` (tag `corr`), `checks.csv` |
| Table 9, Remark 3, Appendix A.8 | `exp07_pilot_channel.py`, `pilot_formula.py`, `pilot_cell.py` | `pilot_channel.csv`, `pilot_formula.csv`, `pilot_cell.csv` |
| Table 10, Section 6.8 | `exp05_checks.py` | `checks.csv` |
| Table 11 | `independent.py xgb 30000 1` | `second_implementation.txt` |
| Table 12 | `exp04_learners.sh treemany` | `learners.csv`, `learner_differences.csv` (tag `many`) |
| Appendix B, first stage in or out of fold | `exp04_learners.sh first` | `first_stage.csv` |
| Appendix B, linear smoothers | `linear_smoother.py` | `linear_smoother.csv` |
| Table 14, Proposition 7, Section 5.4 and Appendix B.5 | [`unstable_selector.py`](code/unstable_selector.py) | [`unstable_selector.json`](results/unstable_selector.json) (key `true_sd`: sizes of the test that divides by the true standard deviation) |
| Table 15, Section 6.9, Appendix B.6 | `exp08_r4.sh compare`, `summarize2.py compare` | `compare.csv`, `compare_pairs.csv` |
| Tables 17 and 18, Section 6.10, Appendix B.7 | `exp08_r4.sh decomp`, `summarize2.py decomp` | `decomposition.csv`, `decomposition_average.csv`; the files ending in `_6000` use only the draws of Table 4 |
| Numbers quoted in the R4 text for Table 3, Section 7, Table 13 and the rows above | `paper_numbers.py` | `paper_numbers.txt` |

Table numbers follow the R4 manuscript. `python code/paper_tables.py` prints the original archived summaries corresponding to Tables 1, 2, 4–10 and 12. `python code/paper_numbers.py` prints every number that the R4 text and tables take from Table 3, Section 7 and Table 13, the selector experiment and the two R4 experiments; the manuscript is built from its output, `results/paper_numbers.txt`, so a table and the sentence that quotes it cannot disagree.

A rerun of `exp06_real.sh data` with the pinned package versions reproduced the archived `real_data.csv` byte for byte, and R4 reports those values (medians of the signed block ratio 2.590% and 0.743%). The values printed in R3 (2.53% and 0.89%) are not reproduced by this code. `results/real_splits.csv` holds the estimates for each of the 20 partitions, and `results/environment.json` records the versions of that rerun. The package does not contain the finite-graph enumeration.

For Table 14, run `python code/unstable_selector.py` from this directory with NumPy installed. Compare the new `unstable_selector.json` here against the archived file in `results/`. Use the default simulation scale for paper-sized runs. Rates are in percent. The selector experiment is separate from `run_all.sh`.

## How to run

    pip install -r requirements.txt        # Python 3.10 or later, and a C compiler (gcc)
    python code/tests.py                   # quick checks, about a minute
    sh run_all.sh                          # original experiments, about ten hours on four cores
    sh code/exp08_r4.sh table3             # R4: Table 3, seconds; then compare, decomp (about four hours on four cores in all) and summary

Run all commands from the folder that contains this file. The C files are compiled on first use. Raw output goes to `out/`, which this package does not contain because of its size.
All random numbers come from fixed seeds, and results do not depend on the number of processes. On another processor architecture the last digits of
floating point results can differ, which can change single rejections among millions.

## Notes

* The same simulated data sets are used for all training designs, and in the learner experiments also for all learners, so differences between
  designs are much more precise than the single rejection rates.
* The real data ship with the Python package `wooldridge`; nothing has to be downloaded by hand.
* `mlexp.py` can be called for any combination: `python code/mlexp.py DGP LAW N P REPS LEARNERS MODE`, for example
  `python code/mlexp.py multi chi2 400 5 1000 rf,xgb full`.
