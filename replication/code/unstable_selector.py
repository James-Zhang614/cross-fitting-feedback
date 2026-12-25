"""A selector with a tie: cycles, sequential training and fold-wise studentisation.

Location model Y_i = tau + eps_i with tau = 0.  Each fold has m = n/K observations,
half with g = +1 and half with g = -1.  A learner chooses between the two weight
functions 1 + c0*g and 1 - c0*g from a training fold:

  slope : sign of the least squares slope of Y on g in the training fold
  var   : the half with the larger mean squared residual is down-weighted

Under homoskedastic errors both candidates are equally good, so the choice never
settles.  The script reports, on common draws,

  * the pooled weighted estimate with its HC3 standard error,
  * the signed deletion correction (individual deletions, selector refitted),
  * the fold-wise studentised statistic of Theorem 6(b),

for two folds that train each other (exchange), two folds of which only the first is
trained on the other (sequential), and a three-cycle.
It also evaluates the limiting rejection probabilities by quadrature, and the size of
the test that divides by the true standard deviation of the estimate (two folds that
train each other, slope selector, normal errors; exact for every n).

Usage:  python unstable_selector.py [scale]     (scale 1.0 = the runs in the paper)
"""
import json
import math
import sys
import time

import numpy as np

Z = 1.959963984540054
C0 = 0.5


def Phi(x):
    return 0.5 * np.vectorize(math.erfc)(-np.asarray(x, dtype=float) / math.sqrt(2.0))


def draw(rng, law, shape):
    if law == "normal":
        return rng.standard_normal(shape)
    if law == "chi3":
        return (rng.chisquare(3.0, shape) - 3.0) / math.sqrt(6.0)
    raise ValueError(law)


def sel_full(Y, g, kind):
    """Selector on a whole fold. Y is (R, m)."""
    if kind == "slope":
        stat = (Y * g).sum(1)
    else:
        e = Y - Y.mean(1, keepdims=True)
        stat = (g * e * e).sum(1)
    return np.where(stat >= 0, 1.0, -1.0)


def sel_del(Y, g, kind):
    """Selector refitted after deleting each observation in turn. Returns (R, m)."""
    R, m = Y.shape
    T = Y.sum(1, keepdims=True)
    if kind == "slope":
        # slope numerator on the fold without j: sum_{l != j} (g_l - gbar_{-j}) Y_l
        N = (Y * g).sum(1, keepdims=True)
        stat = N - g * Y + (g / (m - 1)) * (T - Y)
    else:
        pos = g > 0
        mu = (T - Y) / (m - 1)
        jp = pos[None, :]
        s1p = Y[:, pos].sum(1, keepdims=True) - np.where(jp, Y, 0.0)
        s2p = (Y[:, pos] ** 2).sum(1, keepdims=True) - np.where(jp, Y * Y, 0.0)
        npos = m / 2 - jp
        s1n = Y[:, ~pos].sum(1, keepdims=True) - np.where(~jp, Y, 0.0)
        s2n = (Y[:, ~pos] ** 2).sum(1, keepdims=True) - np.where(~jp, Y * Y, 0.0)
        nneg = m / 2 - (~jp)
        msp = (s2p - 2 * mu * s1p + npos * mu * mu) / npos
        msn = (s2n - 2 * mu * s1n + nneg * mu * mu) / nneg
        stat = msp - msn
    return np.where(stat >= 0, 1.0, -1.0)


def eval_cfg(Y, K, train, kind, c0=C0):
    """One training assignment. train[k] is the fold whose selector weights fold k."""
    R, n = Y.shape
    m = n // K
    Yf = Y.reshape(R, K, m)
    g = np.where(np.arange(m) % 2 == 0, 1.0, -1.0)
    sgn = 1.0 if kind == "slope" else -1.0
    s = np.stack([sel_full(Yf[:, k, :], g, kind) for k in range(K)], 1)
    w = np.ones((R, K, m))
    for k, t in train.items():
        if t is not None:
            w[:, k, :] = 1.0 + sgn * c0 * g[None, :] * s[:, t][:, None]
    sw = w.sum((1, 2))
    tau = (w * Yf).sum((1, 2)) / sw
    res = Yf - tau[:, None, None]
    h = w / sw[:, None, None]
    b = (n / sw)[:, None, None] * res / (1.0 - h)
    H = ((w * b) ** 2).sum((1, 2)) / n ** 2
    gam = np.zeros(R)
    done = set()
    for k, t in train.items():
        if t is not None and train.get(t) == k and (t, k) not in done:
            done.add((k, t))
            dk = s[:, k][:, None] - sel_del(Yf[:, k, :], g, kind)
            dt = s[:, t][:, None] - sel_del(Yf[:, t, :], g, kind)
            gam += 2.0 * c0 ** 2 * (b[:, k, :] * g * dk).sum(1) * (b[:, t, :] * g * dt).sum(1) / n
    v = H + gam / n
    t_hc = tau / np.sqrt(H)
    t_rc = np.where(v > 0, tau / np.sqrt(np.where(v > 0, v, 1.0)), t_hc)
    swk = w.sum(2)
    tauk = (w * Yf).sum(2) / swk
    resk = Yf - tauk[:, :, None]
    hk = w / swk[:, :, None]
    sek = np.sqrt(((w * resk / (1.0 - hk)) ** 2).sum(2)) / swk
    t_seq = (tauk / sek).sum(1) / math.sqrt(K)
    return tau, H, gam, t_hc, t_rc, t_seq


CFGS = {
    "exchange": (2, {0: 1, 1: 0}),
    "sequential": (2, {0: 1, 1: None}),
    "cycle3": (3, {0: 1, 1: 2, 2: 0}),
}


def simulate(law, kind, n, reps, seed, batch=None):
    rng = np.random.default_rng(seed)
    batch = batch or max(100, min(4000, int(3e6 // n)))
    acc = {c: np.zeros(14) for c in CFGS}
    pair = np.zeros(2)
    left = reps
    while left > 0:
        R = min(batch, left)
        left -= R
        Y = draw(rng, law, (R, n))
        dec = {}
        for c, (K, train) in CFGS.items():
            tau, H, gam, t_hc, t_rc, t_seq = eval_cfg(Y, K, train, kind)
            dec[c] = (np.abs(t_hc) > Z).astype(float)
            a = acc[c]
            a[0] += R
            a[1] += (np.abs(t_hc) > Z).sum()
            a[2] += (t_hc > Z).sum()
            a[3] += (t_hc < -Z).sum()
            a[4] += (np.abs(t_rc) > Z).sum()
            a[5] += (np.abs(t_seq) > Z).sum()
            a[6] += (t_seq > Z).sum()
            a[7] += (t_seq < -Z).sum()
            a[8] += (n * tau ** 2).sum()
            a[9] += (n * H).sum()
            a[10] += gam.sum()
            a[11] += (gam != 0).sum()
            a[12] += (t_hc ** 3).sum()
            a[13] += ((np.abs(t_hc) > Z) != (np.abs(t_rc) > Z)).sum()
        d = dec["exchange"] - dec["sequential"]
        pair += (d.sum(), (d * d).sum())
    out = {}
    for c, a in acc.items():
        R = a[0]
        out[c] = dict(
            law=law, selector=kind, n=n, reps=int(R),
            rej_hc=100 * a[1] / R, up_hc=100 * a[2] / R, lo_hc=100 * a[3] / R,
            rej_rc=100 * a[4] / R, rej_seq=100 * a[5] / R, up_seq=100 * a[6] / R, lo_seq=100 * a[7] / R,
            n_mse=a[8] / R, nH=a[9] / R, gamma_hat_mean=a[10] / R, gamma_hat_nonzero=100 * a[11] / R,
            t_hc_third_moment=a[12] / R, rc_differs_from_hc=100 * a[13] / R,
        )
    R = acc["exchange"][0]
    mean = pair[0] / R
    out["exchange"]["minus_sequential"] = 100 * mean
    out["exchange"]["minus_sequential_se"] = 100 * math.sqrt(max(pair[1] / R - mean ** 2, 0.0) / R)
    for d in out.values():
        p = d["rej_hc"] / 100
        d["rej_hc_se"] = 100 * math.sqrt(p * (1 - p) / d["reps"])
        u, l = d["up_hc"] / 100, d["lo_hc"] / 100
        d["up_minus_lo"] = 100 * (u - l)
        d["up_minus_lo_se"] = 100 * math.sqrt((u + l - (u - l) ** 2) / d["reps"])
    return out


def limits(r, c0=C0, sgn=1.0):
    """Limiting laws of the pooled statistic.

    r = 1 and sgn = +1 for the slope selector; r = corr(U, U^2) and sgn = -1 for the
    variance selector, which down-weights the half it finds noisier."""
    x = np.arange(0.0, 9.0, 0.01) + 0.005
    dens = 2.0 * np.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi) * 0.01
    out = {}
    # two folds that train each other
    K = 2
    v = math.sqrt(1.0 + 2.0 * c0 ** 2 / K)
    s0 = math.sqrt(1.0 + 2.0 * c0 ** 2 * (1.0 - r * r) / K)
    a = sgn * c0 * r / math.sqrt(K)
    Rm = x[:, None] + x[None, :]
    W = dens[:, None] * dens[None, :]
    up = (Phi((a * Rm - Z * v) / s0) * W).sum()
    lo = (Phi((-a * Rm - Z * v) / s0) * W).sum()
    out["exchange"] = dict(rej_hc=100 * (up + lo), var_ratio=(1 + (c0 ** 2 / K) * (2 + 4 * r * r / math.pi)) / v ** 2,
                           gamma=4 * c0 ** 2 * r * r / (math.pi * K), vmarg=v ** 2)
    out["sequential"] = dict(rej_hc=5.0, rej_seq=5.0, gamma=0.0, vmarg=1 + c0 ** 2 / 2)
    # three-cycle: W = e1 R1 + e2 R2 + e3 R3 with e1 e2 e3 = 1
    K = 3
    v = math.sqrt(1.0 + c0 ** 2)
    s0 = math.sqrt(1.0 + c0 ** 2 * (1.0 - r * r))
    a = sgn * c0 * r / math.sqrt(K)
    y = np.arange(0.0, 8.0, 0.04) + 0.02
    d = 2.0 * np.exp(-y * y / 2.0) / math.sqrt(2.0 * math.pi) * 0.04
    W3 = d[:, None, None] * d[None, :, None] * d[None, None, :]
    up = lo = 0.0
    for e in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]:
        Wv = e[0] * y[:, None, None] + e[1] * y[None, :, None] + e[2] * y[None, None, :]
        up += 0.25 * (Phi((a * Wv - Z * v) / s0) * W3).sum()
        lo += 0.25 * (Phi((-a * Wv - Z * v) / s0) * W3).sum()
    out["cycle3"] = dict(rej_hc=100 * (up + lo), up_hc=100 * up, lo_hc=100 * lo, gamma=0.0, vmarg=v ** 2,
                         third_cumulant=6 * (2 / math.pi) ** 1.5 * a ** 3 / v ** 3)
    return out


def true_sd_sizes(c0s=(0.25, 0.5, 0.8, 0.95), K=2, alphas=(0.10, 0.05, 0.01, 0.001)):
    """Two folds that train each other, slope selector, normal errors: sqrt(n) * estimate has the law of
    Z + a * e * (R1 + R2), a = c0 / sqrt(K), with R1, R2 half-normal and e a fair sign.  Returns, in per cent, the
    limiting size of the HC3 test and the exact size of the test that divides by the true standard deviation."""
    from statistics import NormalDist
    x = np.arange(0.0, 9.0, 0.01) + 0.005
    dens = 2.0 * np.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi) * 0.01
    S = x[:, None] + x[None, :]
    Wt = dens[:, None] * dens[None, :]
    out = []
    for c0 in c0s:
        a = c0 / math.sqrt(K)
        v_hc = math.sqrt(1.0 + 2.0 * c0 ** 2 / K)
        v_true = math.sqrt(1.0 + c0 ** 2 * (2.0 + 4.0 / math.pi) / K)
        for alpha in alphas:
            z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
            size = lambda t: 100.0 * float(((Phi(a * S - t) + Phi(-a * S - t)) * Wt).sum())
            out.append(dict(c0=c0, K=K, nominal=100 * alpha, var_true=v_true ** 2, var_marg=v_hc ** 2,
                            size_hc3_limit=size(z * v_hc), size_true_sd=size(z * v_true)))
    return out


def main(scale=1.0):
    t0 = time.time()
    res = []
    plan = [(600, 400_000), (2400, 200_000), (9600, 100_000)]
    for law, kind in [("normal", "slope"), ("chi3", "var"), ("normal", "var")]:
        for j, (n, reps) in enumerate(plan):
            reps = max(2000, int(reps * scale))
            seed = [2026122501, {"normal": 0, "chi3": 1}[law], {"slope": 0, "var": 1}[kind], n]
            out = simulate(law, kind, n, reps, seed)
            for c, d in out.items():
                d["assignment"] = c
                res.append(d)
            print(law, kind, n, reps, "%.0fs" % (time.time() - t0),
                  " ".join("%s hc %.3f rc %.3f seq %.3f" % (c, d["rej_hc"], d["rej_rc"], d["rej_seq"]) for c, d in out.items()),
                  flush=True)
    lim = {"slope_normal": limits(1.0), "var_chi3": limits(2.0 / 3.0, sgn=-1.0), "var_normal": limits(0.0, sgn=-1.0)}
    ts = true_sd_sizes()
    json.dump(dict(results=res, limits=lim, c0=C0, true_sd=ts), open("unstable_selector.json", "w"), indent=1)
    print(json.dumps(lim, indent=1))
    for d in ts:
        print("c0 %.2f nominal %5.1f%%  HC3 limit %.4f  true sd %.4f" % (d["c0"], d["nominal"], d["size_hc3_limit"], d["size_true_sd"]))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
