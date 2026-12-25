"""Adaptive learners against versions without selection, under three training assignments and three tests (Section 6.9, Table 15).

Design of Section 6.5: five folds, five features, standardised chi-squared errors with three degrees of freedom. Each replication uses
the data set of mlexp.py with the same index, so results are paired with Table 4.

Learners (label in brackets: S squared pilot residual, L stabilised log square):
  tree    CART of depth three, splits chosen from the outcomes [S]        treef   the eight cells given by the signs of the first three features [S]
  krr     kernel ridge, penalty chosen from four values by leave-one-out [L]  krrf    the same with the penalty fixed [L]
  lasso   lasso on linear and squared terms, penalty by five-fold cross-validation [L]   lassof  the same with the penalty fixed [L]
Assignments: conv (all other folds), oneway (the next two folds), seq (the earlier folds; the first fold has weight one).
Tests: HC3; the signed correction from deletions of 20 blocks (conventional training only: without reciprocal pairs every product is zero);
fold-wise studentisation, which adds the studentised fold estimates and divides by the square root of the number of folds.

usage: python mlexp2.py compare N REPS LEARNER[,LEARNER...] [first replication] [tag]
       python mlexp2.py pilot N REPS            penalties chosen by kernel ridge and the lasso (to fix the penalties of krrf and lassof)
Output: out/cmp_N_LEARNER[tag].npz with one row per replication and design; columns in Q.
"""
import os
for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import sys, time, zlib, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlexp as M, learners as LR

K, BL, Z = M.K, M.BL, M.Z
LAM_KRR = 0.01         # fixed penalty of krrf (times the training size, as in learners.krr): the value that krr chose most often (60%) in the pilot run
LAM_LASSO = 0.085      # fixed penalty of lassof on standardised terms: the median penalty that cross-validation chose in the pilot run
SETS = dict(M.SETS, seq=lambda k: list(range(k)))
DESIGNS = ('conv', 'oneway', 'seq')
Q = ['err', 'v_hc3', 'corr_block', 't_fold', 'err_fold', 'half_fold', 'v_true', 'chosen']
# err: estimate minus truth; v_hc3: HC3 variance; corr_block: block correction (nan when not computed); t_fold: fold-wise studentised statistic;
# err_fold, half_fold: centre minus truth and half-length of the fold-wise 95% interval; v_true: variance with the true weights and normal theory;
# chosen: penalty chosen on the first training set (nan for learners without a penalty)


def cells(X):
    return (X[:, 0] > 0) * 4 + (X[:, 1] > 0) * 2 + (X[:, 2] > 0) * 1


def lasso_fixed(Zf, t, tr, lam, te):
    """lasso at a fixed penalty: the objective, the standardisation and the clipping of learners.enet, without the cross-validation"""
    A = Zf[tr]; mu = A.mean(0); sd = A.std(0); sd = np.where(sd < 1e-10, 1e10, sd)
    Zs = (A - mu) / sd; ym = t.mean(); y = t - ym; n = len(tr)
    G = Zs.T @ Zs / n; c = Zs.T @ y / n; b = np.zeros(len(c))
    for _ in range(2000):
        mx = 0.0
        for j in range(len(c)):
            g = c[j] - G[j] @ b + G[j, j] * b[j]
            nb = (g - lam if g > lam else (g + lam if g < -lam else 0.0)) / G[j, j]
            mx = max(mx, abs(nb - b[j])); b[j] = nb
        if mx < 1e-10: break
    return ym + np.clip((Zf[te] - mu) / sd, -5, 5) @ b


_fit0 = M.fit


def fit(name, lab, t, D, tr, xi2, seed, te):
    if name == 'treef':
        c = cells(D.X); s = np.bincount(c[tr], t, 8); m = np.bincount(c[tr], minlength=8)
        return np.where(m > 0, s / np.maximum(m, 1), t.mean())[c[te]]
    if name == 'krrf': return np.exp(LR.krr(D.X, t, tr, K=D.gram, te=te, lams=(LAM_KRR,)))
    if name == 'lassof': return np.exp(lasso_fixed(D.quad, t, tr, LAM_LASSO, te))
    return _fit0(name, lab, t, D, tr, xi2, seed, te)


M.fit = fit
M.NATURAL.update(treef='S', krrf='L', lassof='L')


def chosen(name, D, tr, seed):
    """penalty chosen on the training rows tr (kernel ridge: multiple of the training size; lasso: on standardised terms)"""
    e, xi2 = M.pilot(D, tr); le = np.log(e * e + 0.01 * np.mean(e * e))
    if name == 'krr': return LR.krr(D.X, le, tr, K=D.gram, te=D.te, lams=(1e-2, 3e-2, 1e-1, 3e-1), full=True)[1][1]
    if name == 'lasso': return LR.enet(D.quad, le, tr, 1.0, seed=seed, coef=True, te=D.te)[2][0]
    return np.nan


def fold_wise(D, w):
    """fold-wise studentisation: weighted least squares and HC3 within each fold"""
    n = D.n; H = D.H[:n]; y = D.y[:n]; num = 0.0; den = 0.0
    for k in range(K):
        ii = np.flatnonzero(D.fold == k); Hk = H[ii]; wk = w[ii]; A = Hk * wk[:, None]; Mk = np.linalg.inv(Hk.T @ A); bk = Mk @ (A.T @ y[ii]); u = y[ii] - Hk @ bk
        lev = ((Hk @ Mk) * Hk).sum(1) * wk; ck = (Hk @ Mk[:, 1]) * u / (1 - lev); se = np.sqrt(((ck * wk) ** 2).sum())
        num += (bk[1] - 1) / se; den += 1 / se
    return num / np.sqrt(K), num / den, Z * np.sqrt(K) / den


def replicate(a):
    n, names, rep = a
    rng = np.random.default_rng(np.random.SeedSequence([20261223, zlib.crc32(b'multi-chi2'), n, 5, rep])); D = M.Data(rng, 'multi', n, 5, 'chi2'); out = {}
    w0 = 1 / D.v; H = D.H[:n]; vt = np.linalg.inv(H.T @ (H * w0[:, None]))[1, 1]; seedb = rep * 1000
    BM = (np.arange(K * BL)[:, None] == D.block[None]).astype(float)

    def record(w, minus=None, pen=np.nan):
        b, V, c = M.wls(D, w); G = np.nan
        if minus is not None: Mb = BM @ (c[:, None] * (w[:, None] - minus)); G = (Mb * Mb.T).sum()
        return [b, V, G, *fold_wise(D, w), vt, pen]
    out['ols'] = record(np.ones(n)); out['true'] = record(w0)
    for nm in names:
        N = M.NATURAL[nm]; ch = {}

        def est(folds, drop=None):
            if drop is not None and drop // BL not in folds: drop = None
            key = (tuple(sorted(folds)), drop)
            if key not in ch:
                tr = np.flatnonzero(np.isin(D.fold, folds) & (D.block != (-1 if drop is None else drop)))
                ch[key] = M.variance(nm, N, D, tr, seedb + sum(1 << j for j in folds))
            return ch[key]

        def assemble(des):
            w = np.ones(n)
            for k in range(K):
                fo = SETS[des](k)
                if fo: ii = D.fold == k; w[ii] = 1 / est(fo)[:n][ii]
            return w
        w = assemble('conv'); W = np.repeat(w[:, None], K * BL, 1)
        for k in range(K):
            ii = np.flatnonzero(D.fold == k)
            for b in range(K * BL):
                if b // BL != k: W[ii, b] = 1 / est(SETS['conv'](k), b)[:n][ii]
        tr0 = np.flatnonzero(np.isin(D.fold, SETS['conv'](0)))
        out[nm + ' conv'] = record(w, W, chosen(nm, D, tr0, seedb + sum(1 << j for j in SETS['conv'](0))))
        out[nm + ' oneway'] = record(assemble('oneway')); out[nm + ' seq'] = record(assemble('seq'))
    return out


def chunk(a): return [replicate((a[0], a[1], r)) for r in a[2]]


def run(n, R, names, start=0, tag='', workers=None):
    LR.build(); t = time.time(); step = 20; jobs = [(n, names, range(i, min(i + step, start + R))) for i in range(start, start + R, step)]
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex: res = [x for c in ex.map(chunk, jobs) for x in c]
    des = list(res[0]); A = np.array([[x[d] for d in des] for x in res]); f = 'out/cmp_%d_%s%s.npz' % (n, '-'.join(names), tag)
    np.savez_compressed(f, A=A, des=des, Q=Q, start=start); print(f, A.shape, '%.0fs' % (time.time() - t), flush=True); summary(A, des); return A, des


def summary(A, des):
    for i, d in enumerate(des):
        a = A[:, i]; t = np.abs(a[:, 0]); s = a[:, 1] + a[:, 2]; s = np.where(s > 0, s, a[:, 1])
        print('  %-14s HC3 %.2f  signed %s  fold-wise %.2f | mse/true %.3f  fold-wise mse/true %.3f | chosen %s' % (
            d, 100 * (t > Z * np.sqrt(a[:, 1])).mean(), '%.2f' % (100 * (t > Z * np.sqrt(s)).mean()) if np.isfinite(a[:, 2]).all() else '  - ',
            100 * (np.abs(a[:, 3]) > Z).mean(), (a[:, 0] ** 2).mean() / a[:, 6].mean(), (a[:, 4] ** 2).mean() / a[:, 6].mean(),
            ' '.join('%g:%.0f%%' % (v, 100 * c / len(a)) for v, c in zip(*np.unique(np.round(a[:, 7], 4), return_counts=True))) if np.isfinite(a[:, 7]).all() and len(np.unique(np.round(a[:, 7], 4))) < 8 else
            ('median %.4f' % np.median(a[:, 7]) if np.isfinite(a[:, 7]).all() else '-')), flush=True)


def pilot_one(a):
    n, rep = a
    rng = np.random.default_rng(np.random.SeedSequence([20261223, zlib.crc32(b'multi-chi2'), n, 5, rep])); D = M.Data(rng, 'multi', n, 5, 'chi2')
    tr = np.flatnonzero(np.isin(D.fold, SETS['conv'](0))); s = rep * 1000 + sum(1 << j for j in SETS['conv'](0)); return chosen('krr', D, tr, s), chosen('lasso', D, tr, s)


def pilot(n, R):
    LR.build()
    with ProcessPoolExecutor(os.cpu_count()) as ex: a = np.array(list(ex.map(pilot_one, [(n, r) for r in range(R)], chunksize=20)))
    v, c = np.unique(a[:, 0], return_counts=True); print('kernel ridge, chosen penalty:', ' '.join('%g: %.1f%%' % (x, 100 * y / R) for x, y in zip(v, c)))
    print('lasso, chosen penalty: quartiles %.4f %.4f %.4f, mean %.4f' % (*np.quantile(a[:, 1], [.25, .5, .75]), a[:, 1].mean()))


if __name__ == '__main__':
    os.makedirs('out', exist_ok=True)
    if sys.argv[1] == 'pilot': pilot(int(sys.argv[2]), int(sys.argv[3]))
    else:
        n, R, names = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(',')
        for nm in names: run(n, R, [nm], start=int(sys.argv[5]) if len(sys.argv) > 5 else 0, tag=sys.argv[6] if len(sys.argv) > 6 else '')
