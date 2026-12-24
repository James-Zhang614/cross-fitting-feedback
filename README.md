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
