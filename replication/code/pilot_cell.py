"""Appendix A.8: contribution of the pilot regression to the hidden share for squared residuals.

One cell with m training residuals per weight function, K = 5 folds and chi-square(3) errors.
h is r'(sum r r')^{-1} r over the training set. The same errors are used with and without the pilot
regression, so the difference of the two hidden shares is precise. It is compared with
    {(16(1+s) - 2) zeta^2 + 4 s} h / m,   s = (K-2)/(K-1).
The last line gives the factor by which the variation of the regressor within the ten bins of the
pilot design lowers the sum over cells of pi_b h_b."""
import csv, math, os
import numpy as np

def cell(m, h, reps, seed, K=5, batch=20000):
    rng = np.random.default_rng(seed); nb = m // (K - 1); s = (K - 2) / (K - 1); z2 = 8 / 3
    mu = np.zeros(4); sq = np.zeros((4, 4)); n = 0; rest = (h - h * h * m) / (K - 1)
    while n < reps:
        U = (rng.chisquare(3, (batch, K, nb)) - 3) / math.sqrt(6)
        s1 = U.sum(2); s2 = (U ** 2).sum(2)
        t1 = s1.sum(1, keepdims=True) - s1; t2 = s2.sum(1, keepdims=True) - s2
        z = rng.normal(0, math.sqrt(rest), (batch, K)); d = h * t1 + z.sum(1, keepdims=True) - z   # pilot error
        v = []
        for A in (t2 / m, (t2 - 2 * d * t1 + m * d * d) / m):                                        # average label
            v += [(s1 / A).sum(1) ** 2, (s2 / A ** 2).sum(1)]
        v = np.array(v); mu += v.sum(1); sq += v @ v.T; n += batch
    mu /= n; C = sq / n - np.outer(mu, mu)
    g = np.array([-1 / mu[1], mu[0] / mu[1] ** 2, 1 / mu[3], -mu[2] / mu[3] ** 2])
    return mu[0] / mu[1] - 1, mu[2] / mu[3] - 1, math.sqrt(g @ C @ g / n), ((16 * (1 + s) - 2) * z2 + 4 * s) * h / m

def bins(B=10):
    phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    from statistics import NormalDist
    q = [NormalDist().inv_cdf(b / B) for b in range(1, B)]
    f = [0] + [phi(x) for x in q] + [0]; g = [0] + [x * phi(x) for x in q] + [0]
    m1 = [B * (f[b] - f[b + 1]) for b in range(B)]; m2 = [1 + B * (g[b] - g[b + 1]) for b in range(B)]
    return sum(a * a * (1 + c) for a, c in zip(m1, m2)) / B / 4

os.makedirs("results", exist_ok=True)
with open("results/pilot_cell.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["residuals per cell", "h", "share, true errors", "share, residuals", "difference", "standard error", "formula", "ratio", "s.e. of ratio"])
    for i, (m, h, reps) in enumerate(((32, .0125, 4_000_000), (32, .002, 8_000_000), (128, .002, 8_000_000), (256, .001, 20_000_000))):
        a, b, se, f = cell(m, h, reps, 11 + i)
        w.writerow([m, h, f"{a:.6f}", f"{b:.6f}", f"{b-a:.6f}", f"{se:.6f}", f"{f:.6f}", f"{(b-a)/f:.3f}", f"{se/f:.3f}"]); fh.flush()
        print(f"m={m:4d} h={h:.4f}  with true errors {100*a:.3f}%  with residuals {100*b:.3f}%  difference {100*(b-a):.4f}% ({100*se:.4f})  formula {100*f:.4f}%  ratio {(b-a)/f:.2f} ({se/f:.2f})", flush=True)
    w.writerow(["factor for variation within the ten bins", "", "", "", "", "", "", f"{bins():.3f}", ""])
    print(f"factor for variation within the ten bins {bins():.3f}")
