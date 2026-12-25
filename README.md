# Who Trains Whom? Inference with Cross-Fitted Regression Weights

Wencheng Zhang · UC San Diego · Working paper, 2026

[Paper](manuscript.pdf) · [Replication instructions](replication/README.md) · [Code](replication/code/) · [Results](replication/results/)

When two folds train each other’s regression weights, their scores can be correlated. This paper derives an identity for that covariance and compares changes to the training design, standard errors and training labels across eight learning algorithms.

In the four-fold experiment with skewed errors, a nominal 5% HC3 test rejected in 6.29% of samples under reciprocal exchange and 5.28% under a four-cycle. Both assignments used the same four fitted functions. Section 5.4 shows why eliminating reciprocal pairs alone does not guarantee a normal limit for adaptive learners.

## R3 selector experiment (Table 14)

[Simulation and quadrature](replication/code/unstable_selector.py) · [Saved results](replication/results/unstable_selector.json)

From the repository root, with NumPy installed, run the following in a fresh output directory. The script writes `unstable_selector.json` in its working directory.

```sh
mkdir -p rerun-selector
(cd rerun-selector && python ../replication/code/unstable_selector.py)
```

The default run uses 400,000, 200,000 and 100,000 draws per scenario at sample sizes 600, 2,400 and 9,600. Each draw is shared across training assignments. The JSON contains rates in percent, paired differences in percentage points and numerical limiting probabilities.

## R4 additions

[Table 3 program](replication/code/one_residual.py) · [Learner comparison](replication/code/mlexp2.py) · [Summaries](replication/code/summarize2.py) · [Numbers in the paper](replication/results/paper_numbers.txt)

* `one_residual.py` regenerates Table 3 by exact count-based simulation (500,000 samples per row, fixed seeds).
* The eight real regressions were rerun with fixed seeds and pinned versions. The rerun equals the archived `real_data.csv` byte for byte, and Section 7, Table 13 and Figure 5 of R4 are generated from that one file by `paper_numbers.py` and `tables.py realfig`.
* `unstable_selector.py` also reports the size of the test that divides by the true standard deviation (Proposition 7).
* `mlexp2.py` compares learners with and without selection under conventional, one-way and sequential training with three tests (Section 6.9); `mlexp.py ... decomp` adds fresh-data training for the alternative labels, and `summarize2.py` splits the excess rejection rate into shape, level and denominator terms (Section 6.10).

Run them from `replication/` with `sh code/exp08_r4.sh table3`, `compare`, `decomp` and `summary`.

## Quick checks

Run the following commands from the repository root with Python 3.10 or later and GCC installed.

```sh
cd replication
python -m pip install -r requirements.txt
python code/tests.py
python code/check_identities.py
```

## Reproduction and verification

[Verification script](verify.py) · [Pilot comparison](pilot_verification.csv) · [Original pilot results](replication/results/pilot.csv) · [Paired differences](replication/results/pilot_differences.csv)

From the repository root, after installing the package requirements above, run the following in a disposable environment with a C compiler.

```sh
python verify.py
python verify.py --pilot
```

The first command compiles the original programs in a temporary directory, runs the learner and simulation tests, prints the two Monte Carlo identity diagnostics, and checks that ten sets of paper tables render from the archived CSVs. It also checks the median signed block ratios in the earlier archive of 40 dataset–learner combinations. Those archived medians (2.590% and 0.743%) are the values of R4 Section 7; a rerun with fixed seeds and pinned versions reproduced the archive exactly. The values printed in R3 (2.53% and 0.89%) are not reproduced by this code. This check uses saved estimates.

The second command includes the same checks, then simulates four million paired data sets per error law for three laws with seed 11. It builds new summaries without using the archived pilot CSVs, compares all row labels and numeric columns, and writes the comparison above. The tolerance is 1e-5 relative plus 1e-8 absolute. In the recorded rerun all 609 numeric entries were identical at saved CSV precision. With chi-squared errors, reciprocal pairs rejected 6.290% of the time and cycles 5.279%.

The verification run used Python 3.12 on Linux with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. The original package preserves the original dependency specifications. The additional wrapper and documentation were prepared with AI assistance. This rerun covers Experiment 1 and the checks above. It does not certify every other experiment, the mathematical proofs or an independent review by a third party.

To rebuild the original experiments, use a fresh checkout and run `cd replication && sh run_all.sh` as described in the [package guide](replication/README.md). This command writes new results into that checkout. The R3 selector experiment runs separately as shown above, and the R4 experiments with `sh code/exp08_r4.sh`. See the package guide for coverage by table. Simulations use the included data generators. The real regressions use data distributed with the Python package `wooldridge`.
