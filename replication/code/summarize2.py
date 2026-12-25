"""Summaries of the experiments of Sections 6.9 and 6.10 from the raw output in out/.
usage: python summarize2.py [compare] [decomp]        writes results/compare.csv, results/decomposition.csv, results/decomposition_average.csv
Monte Carlo errors of rates are binomial; errors of differences are paired; errors of quantities that involve an estimated
standard deviation or an estimated mean variance come from a bootstrap over replications (seed 20261226, 400 resamples)."""
import os, sys, math, glob, numpy as np, pandas as pd

Z = 1.959963984540054
NAME = ('tree', 'rf', 'xgb', 'nn', 'sb', 'krr', 'lasso', 'enet')
size_of = lambda rho: 100 * math.erfc(Z / math.sqrt(1 + rho) / math.sqrt(2))


def se_rate(x): return 100 * x.std(ddof=1) / math.sqrt(len(x))


def compare():
    rows = []; keep = {}
    for f in sorted(glob.glob('out/cmp_*.npz')):
        if '_test' in f: continue
        z = np.load(f, allow_pickle=True); A = z['A']; des = [str(d) for d in z['des']]; n = int(os.path.basename(f).split('_')[1])
        ols = A[:, des.index('ols')]; mse_ols = (ols[:, 0] ** 2).mean(); len_ols = 2 * Z * np.sqrt(ols[:, 1]).mean()
        for i, d in enumerate(des):
            a = A[:, i]; t = np.abs(a[:, 0]); hc = t > Z * np.sqrt(a[:, 1]); fw = np.abs(a[:, 3]) > Z
            q = dict(n=n, design=d, reps=len(a), rej_hc3=100 * hc.mean(), rej_hc3_se=se_rate(hc), rej_fold=100 * fw.mean(), rej_fold_se=se_rate(fw),
                     mse_vs_ols=(a[:, 0] ** 2).mean() / mse_ols, mse_fold_vs_ols=(a[:, 4] ** 2).mean() / mse_ols,
                     length_vs_ols=2 * Z * np.sqrt(a[:, 1]).mean() / len_ols, length_fold_vs_ols=2 * a[:, 5].mean() / len_ols)
            if np.isfinite(a[:, 2]).all():
                v = a[:, 1] + a[:, 2]; sg = t > Z * np.sqrt(np.where(v > 0, v, a[:, 1])); pp = t > Z * np.sqrt(a[:, 1] + np.maximum(a[:, 2], 0))
                q.update(rej_signed=100 * sg.mean(), rej_signed_se=se_rate(sg), rej_positive=100 * pp.mean(), signed_minus_hc3=100 * (sg.mean() - hc.mean()),
                         signed_minus_hc3_se=se_rate(sg.astype(float) - hc), ratio_block=a[:, 2].mean() / a[:, 1].mean(),
                         ratio_block_se=a[:, 2].std(ddof=1) / a[:, 1].mean() / math.sqrt(len(a)), fallback=100 * (v <= 0).mean(),
                         ratio_block_sd=a[:, 2].std(ddof=1) / a[:, 1].mean(), negative=100 * (a[:, 2] < 0).mean())
                keep[n, d] = (hc, sg, fw)
            else: keep[n, d] = (hc, None, fw)
            if np.isfinite(a[:, 7]).all():
                u, c = np.unique(np.round(a[:, 7], 4), return_counts=True)
                q['chosen'] = ' '.join('%g:%.1f%%' % (x, 100 * y / len(a)) for x, y in zip(u, c)) if len(u) < 8 else 'quartiles %.3f %.3f %.3f' % tuple(np.quantile(a[:, 7], [.25, .5, .75]))
            if d not in ('ols', 'true') or f.endswith('_tree.npz'): rows.append(q)
    d = pd.DataFrame(rows); os.makedirs('results', exist_ok=True); d.to_csv('results/compare.csv', index=False, float_format='%.6g')
    # paired differences between the learner with selection and the one without, on common replications
    P = []
    for n in sorted({k[0] for k in keep}):
        for a_, b_ in (('tree', 'treef'), ('krr', 'krrf'), ('lasso', 'lassof')):
            for des in ('conv', 'oneway', 'seq'):
                if (n, a_ + ' ' + des) not in keep or (n, b_ + ' ' + des) not in keep: continue
                x, y = keep[n, a_ + ' ' + des], keep[n, b_ + ' ' + des]; m = min(len(x[0]), len(y[0]))
                for j, test in ((0, 'hc3'), (1, 'signed'), (2, 'fold')):
                    if x[j] is None: continue
                    dd = x[j][:m].astype(float) - y[j][:m]; P.append(dict(n=n, pair=a_ + ' - ' + b_, assignment=des, test=test, reps=m, difference=100 * dd.mean(), se=se_rate(dd)))
    pd.DataFrame(P).to_csv('results/compare_pairs.csv', index=False, float_format='%.6g')
    print(d.to_string(index=False, float_format=lambda x: '%.3f' % x)); print(pd.DataFrame(P).to_string(index=False, float_format=lambda x: '%.3f' % x))


def load_decomp(ln):
    A = []
    for tag in ('_decomp', '_decomp_extra'):
        f = 'out/ml_multi_chi2_400_5_%s%s.npz' % (ln, tag)
        if os.path.exists(f): z = np.load(f, allow_pickle=True); A.append(z['A'].astype(float)); des = [str(d) for d in z['des']]
    return np.vstack(A), des


def parts(a, idx=None):
    """a: replications x 15 for one design. Returns sizes (per cent) with HC3, with the mean of HC3 and with the true standard deviation, E H / Var, Var,
    the coefficient of variation of H, the correlation of H with the squared error, the kurtosis of the error, the variance of the score
    normalised with the true weights (mean of its square), and the mean of H."""
    if idx is not None: a = a[idx]
    t = np.abs(a[:, 0]); var = (a[:, 0] ** 2).mean(); mh = a[:, 1].mean()
    return np.array([100 * (t > Z * np.sqrt(a[:, 1])).mean(), 100 * (t > Z * math.sqrt(mh)).mean(), 100 * (t > Z * math.sqrt(var)).mean(), mh / var, var,
                     a[:, 1].std() / mh, np.corrcoef(a[:, 0] ** 2, a[:, 1])[0, 1], (a[:, 0] ** 4).mean() / var ** 2, a[:, 6].mean(), mh])


def decomp(first=None, B=400):
    rows = []; store = {}
    for ln in NAME:
        try: A, des = load_decomp(ln)
        except Exception as e: print('missing', ln, e); continue
        if first: A = A[:first]
        N = 'S' if ln in NAME[:5] else 'L'; T = 'T' if N == 'S' else 'D'; R = len(A); mse_ols = (A[:, des.index('ols'), 0] ** 2).mean()
        for lab, L in (('baseline', N), ('alternative', T)):
            c = A[:, des.index('%s conv %s' % (ln, L))]; f = A[:, des.index('%s fresh %s' % (ln, L))]; store[ln, lab] = (c, f)
            pc, pf = parts(c), parts(f); rho = c[:, 4].mean() / c[:, 3].mean(); rho_se = c[:, 4].std(ddof=1) / c[:, 3].mean() / math.sqrt(R)
            hc_c = np.abs(c[:, 0]) > Z * np.sqrt(c[:, 1]); hc_f = np.abs(f[:, 0]) > Z * np.sqrt(f[:, 1])
            rows.append(dict(learner=ln, label=lab, reps=R, rho=rho, rho_se=rho_se, predicted_excess=size_of(rho) - 5,
                             rej_conv=pc[0], rej_fresh=pf[0], conv_minus_fresh=pc[0] - pf[0], conv_minus_fresh_se=se_rate(hc_c.astype(float) - hc_f),
                             conv_meanH=pc[1], fresh_meanH=pf[1], conv_true=pc[2], fresh_true=pf[2], conv_EH_over_var=pc[3], fresh_EH_over_var=pf[3],
                             var_ratio_conv_fresh=pc[4] / pf[4], mse_conv_vs_ols=pc[4] / mse_ols, mse_fresh_vs_ols=pf[4] / mse_ols,
                             conv_cvH=pc[5], fresh_cvH=pf[5], conv_corr=pc[6], fresh_corr=pf[6], conv_kurt=pc[7], fresh_kurt=pf[7]))
    d = pd.DataFrame(rows); os.makedirs('results', exist_ok=True); d.to_csv('results/decomposition%s.csv' % ('_%d' % first if first else ''), index=False, float_format='%.6g')
    # averages over the learners, with bootstrap errors (all learners share the replications)
    lns = [ln for ln in NAME if (ln, 'baseline') in store]; R = min(len(store[ln, 'baseline'][0]) for ln in lns); rng = np.random.default_rng(20261226)
    def stats(idx):
        o = {}
        for lab in ('baseline', 'alternative'):
            v = np.zeros(26)
            for ln in lns:
                c, f = store[ln, lab]; pc, pf = parts(c[:R], idx), parts(f[:R], idx); cc = c[:R] if idx is None else c[:R][idx]
                rho = cc[:, 4].mean() / cc[:, 3].mean()
                v += np.array([rho, size_of(rho) - 5, pc[0], pf[0], pc[0] - pf[0], pc[2] - 5, pf[2] - 5, pc[1] - pc[2], pf[1] - pf[2], pc[0] - pc[1], pf[0] - pf[1], pc[3] / pf[3],
                               pc[3], pf[3], pc[4] / pf[4], pc[5], pf[5], pc[6], pf[6], pc[7], pf[7],
                               (pc[2] - 5) - (pf[2] - 5), (pc[1] - pc[2]) - (pf[1] - pf[2]), (pc[0] - pc[1]) - (pf[0] - pf[1]), pc[8] / pf[8], pc[9] / pf[9]])
            o[lab] = v / len(lns)
        o['difference'] = o['baseline'] - o['alternative']; return o
    est = stats(None); boot = [stats(rng.integers(0, R, R)) for _ in range(B)]
    cols = ['rho', 'predicted_excess', 'rej_conv', 'rej_fresh', 'conv_minus_fresh', 'shape_conv', 'shape_fresh', 'level_conv', 'level_fresh', 'noise_conv', 'noise_fresh', 'EH_over_var_conv_vs_fresh',
            'EH_over_var_conv', 'EH_over_var_fresh', 'var_ratio_conv_fresh', 'cvH_conv', 'cvH_fresh', 'corr_conv', 'corr_fresh', 'kurt_conv', 'kurt_fresh', 'shape_gap', 'level_gap', 'noise_gap', 'score_ratio_conv_fresh', 'meanH_ratio_conv_fresh']
    out = []
    for k in ('baseline', 'alternative', 'difference'):
        se = np.std([b[k] for b in boot], 0, ddof=1); out.append(dict(row=k, reps=R, learners=len(lns), **{c: est[k][i] for i, c in enumerate(cols)}, **{c + '_se': se[i] for i, c in enumerate(cols)}))
    a = pd.DataFrame(out); a.to_csv('results/decomposition_average%s.csv' % ('_%d' % first if first else ''), index=False, float_format='%.6g')
    pd.set_option('display.width', 250); print(d.round(3).to_string(index=False)); print(a.round(3).T.to_string())


if __name__ == '__main__':
    what = sys.argv[1:] or ['compare', 'decomp']
    if 'compare' in what: compare()
    if 'decomp' in what: decomp(); decomp(first=6000)
