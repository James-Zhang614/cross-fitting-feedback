# Who Trains Whom? Cross-Fitting Feedback and Valid Inference with Machine-Learned Weights

Wencheng Zhang · UC San Diego · Working paper, 2026

[Paper](manuscript.pdf) · [Replication instructions](replication/README.md) · [Code](replication/code/) · [Results](replication/results/)

When two folds train each other’s regression weights, their scores can be correlated. This paper derives an identity for that covariance and compares changes to the training design, standard errors and training labels across eight learning algorithms.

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

The first command compiles the original programs in a temporary directory, runs the learner and simulation tests, prints the two Monte Carlo identity diagnostics, and checks that ten sets of paper tables render from the archived CSVs. It also recalculates the median hidden share for 40 data–learner combinations. The estimates are 2.590% for natural labels and 0.743% for decorrelated labels. This last step uses saved estimates.

The second command includes the same checks, then simulates four million paired data sets per error law for three laws with seed 11. It builds new summaries without using the archived pilot CSVs, compares all row labels and numeric columns, and writes the comparison above. The tolerance is 1e-5 relative plus 1e-8 absolute. In the recorded rerun all 609 numeric entries were identical at saved CSV precision. With chi-squared errors, reciprocal pairs rejected 6.290% of the time and cycles 5.279%.

The verification run used Python 3.12 on Linux with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. The original package preserves the original dependency specifications. The additional wrapper and documentation were prepared with AI assistance. This rerun covers Experiment 1 and the checks above. It does not certify every other experiment, the mathematical proofs or an independent review by a third party.

For a full rebuild, use a fresh checkout and run `cd replication && sh run_all.sh` as described in the [package guide](replication/README.md). This command writes new results into that checkout. Simulations use the included data generators. The real regressions use data distributed with the Python package `wooldridge`.
