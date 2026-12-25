"""Table 3: two-fold location tests with one training residual per prediction (Sections 4.2 and 6.2).

Design. Location model with n/2 independent pairs, one member in each of two folds, unit error variance.
The errors are U = V/sqrt(2) with V from a two-point law (values -1, 2 with probabilities 2/3, 1/3) or a
four-point law with zero third moment (values -2, -1, 1, 3 with probabilities 4, 5, 10, 1 over 20).
Each observation is weighted by w(e) = 1/min{5, max(e^2, 1/3)}, where e is its partner's residual from the
intercept fitted in the partner's fold.  The estimate is the weighted mean.  HC3 is the usual estimator.
The correction uses individual deletions: the pilot is held fixed and the weight is 1 when the partner is
deleted, so only the two members of a pair enter a product.  The signed test uses H + C and falls back on H
when that is not positive; the positive-part test uses H + max(C, 0).

Method. All statistics depend on a sample only through the counts of the m x m pair types (m = 2 or 4 values
of V), which are multinomial.  The program draws these counts, so a row with 1,638,400 observations costs
the same as one with 100.  check() verifies the count formulas against a direct calculation on single
observations.

usage: python one_residual.py [replications per row]        writes results/one_residual.csv
"""
import os, sys, math, numpy as np

Z = 1.959963984540054
LAWS = {  # name: (values of V, probabilities, population ratio rho)
    "two-point": (np.array([-1.0, 2.0]), np.array([2.0, 1.0]) / 3.0, 2.0 / 11.0),
    "four-point": (np.array([-2.0, -1.0, 1.0, 3.0]), np.array([4.0, 5.0, 10.0, 1.0]) / 20.0, 18.0 / 989.0),
}
SIZES = (100, 400, 1600, 6400, 102400, 1638400)
SEED = 20261225


def weight(e):
    return 1.0 / np.minimum(5.0, np.maximum(e * e, 1.0 / 3.0))


def from_counts(c, v):
    """c: counts of pair types, shape (S, m, m), first index fold 1, second index fold 2.
    Returns the estimate, H and C for each of the S samples."""
    u = v / math.sqrt(2.0)
    N = c.sum((1, 2)).astype(float)                    # pairs per sample
    n = 2.0 * N
    m1 = (c.sum(2) @ u) / N                            # intercepts fitted in fold 1 and fold 2
    m2 = (c.sum(1) @ u) / N
    e1 = u[None, :] - m1[:, None]                      # residual of a fold-1 member with value a
    e2 = u[None, :] - m2[:, None]
    w1 = weight(e2)[:, None, :] + 0.0 * c              # weight of the fold-1 member of pair (a, b): from the partner's residual
    w2 = weight(e1)[:, :, None] + 0.0 * c
    y1 = u[None, :, None] + 0.0 * c
    y2 = u[None, None, :] + 0.0 * c
    sw = (c * (w1 + w2)).sum((1, 2))
    tau = (c * (w1 * y1 + w2 * y2)).sum((1, 2)) / sw
    r1 = (y1 - tau[:, None, None]) / (1.0 - w1 / sw[:, None, None])      # leave-one-out residuals
    r2 = (y2 - tau[:, None, None]) / (1.0 - w2 / sw[:, None, None])
    H = (c * ((w1 * r1) ** 2 + (w2 * r2) ** 2)).sum((1, 2)) / sw ** 2
    C = 2.0 * (c * r1 * r2 * (w1 - 1.0) * (w2 - 1.0)).sum((1, 2)) / sw ** 2
    return tau, H, C


def direct(a, b, v):
    """the same statistics from single observations: a, b are the indices of V for the two members of each pair"""
    u = v / math.sqrt(2.0)
    y1, y2 = u[a], u[b]
    n = 2 * len(a)
    w1 = weight(y2 - y2.mean()); w2 = weight(y1 - y1.mean())
    w = np.r_[w1, w2]; y = np.r_[y1, y2]
    tau = (w * y).sum() / w.sum()
    h = w / w.sum()
    bq = (n / w.sum()) * (y - tau) / (1.0 - h)                       # b_i of equation (22)
    H = ((w * bq) ** 2).sum() / n ** 2
    A = w - 1.0                                                       # change of the weight when the partner is deleted
    gamma = 2.0 * (bq[: n // 2] * bq[n // 2:] * A[: n // 2] * A[n // 2:]).sum() / n
    return tau, H, gamma / n


def check(reps=300):
    rng = np.random.default_rng([SEED, 99])
    worst = 0.0
    for name, (v, p, _) in LAWS.items():
        m = len(v)
        for n in (100, 400):
            for _ in range(reps):
                a = rng.choice(m, n // 2, p=p); b = rng.choice(m, n // 2, p=p)
                c = np.zeros((1, m, m)); np.add.at(c[0], (a, b), 1.0)
                x = np.array(direct(a, b, v)); z = np.array([q[0] for q in from_counts(c, v)])
                worst = max(worst, float(np.abs(x - z).max()))
    assert worst < 1e-12, worst
    return worst


def tests(tau, H, C):
    t = np.abs(tau)
    signed = np.where(H + C > 0, H + C, H)
    return t > Z * np.sqrt(H), t > Z * np.sqrt(signed), t > Z * np.sqrt(H + np.maximum(C, 0.0))


def run(reps=500000, chunk=50000):
    rows = []
    for li, (name, (v, p, rho)) in enumerate(LAWS.items()):
        pp = np.outer(p, p).ravel(); m = len(v)
        limit = 100 * math.erfc(Z / math.sqrt(1.0 + rho) / math.sqrt(2.0))
        for n in SIZES:
            rng = np.random.default_rng([SEED, li, n]); R = []
            for start in range(0, reps, chunk):
                k = min(chunk, reps - start)
                c = rng.multinomial(n // 2, pp, size=k).reshape(k, m, m).astype(float)
                R.append(np.stack(tests(*from_counts(c, v)), 1))
            R = np.vstack(R).astype(float)
            d = R[:, 0] - R[:, 1]
            rows.append(dict(law=name, rho=rho, n=n, reps=len(R), rej_hc3=100 * R[:, 0].mean(), rej_signed=100 * R[:, 1].mean(),
                             rej_positive=100 * R[:, 2].mean(), hc3_minus_signed=100 * d.mean(),
                             hc3_minus_signed_se=100 * d.std(ddof=1) / math.sqrt(len(R)),
                             rej_hc3_se=100 * R[:, 0].std(ddof=1) / math.sqrt(len(R)), limit_hc3=limit))
            print("%-10s n=%8d  HC3 %.3f  signed %.3f  positive %.3f  difference %.3f (%.3f)  limit HC3 %.3f" % (
                name, n, rows[-1]["rej_hc3"], rows[-1]["rej_signed"], rows[-1]["rej_positive"], rows[-1]["hc3_minus_signed"],
                rows[-1]["hc3_minus_signed_se"], limit), flush=True)
    return rows


if __name__ == "__main__":
    import pandas as pd
    print("count formulas against single observations: largest difference %.1e" % check())
    rows = run(int(sys.argv[1]) if len(sys.argv) > 1 else 500000)
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/one_residual.csv", index=False, float_format="%.6g")
