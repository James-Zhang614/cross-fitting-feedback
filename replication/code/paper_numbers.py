"""Every number that the fourth-round text and tables take from the new or rerun experiments, as lines "key value".
usage: python code/paper_numbers.py [section ...] > results/paper_numbers.txt      (sections: t3 real selector compare decomp; default all)
The manuscript build reads this file and nothing else for those numbers, so a table and the sentence that quotes it cannot disagree.
Inputs: results/one_residual.csv, results/real_data.csv, results/real_shape.csv, results/unstable_selector.json,
results/compare.csv, results/compare_pairs.csv, results/decomposition.csv, results/decomposition_average.csv."""
import sys, os, json, pandas as pd, numpy as np

R = lambda f: pd.read_csv('results/%s.csv' % f)
SETS = ('401k', 'smoking', 'wage1976', 'women1975', 'earnings', 'wage1976m', 'housing', 'gifts')
LEARN = ('rf', 'xgb', 'nn', 'sb', 'lasso')
base = lambda ln: 'convL' if ln == 'lasso' else 'convS'
alt = lambda ln: 'convD' if ln == 'lasso' else 'convT'


def out(key, value, fmt='%.3f'):
    print(key, value if isinstance(value, str) else fmt % value)


def t3():
    d = R('one_residual'); laws = list(dict.fromkeys(d.law))
    for law, tag in zip(laws, ('two', 'four')):
        g = d[d.law == law]; out('t3.%s.limit' % tag, g.limit_hc3.iloc[0], '%.2f'); out('t3.%s.reps' % tag, int(g.reps.iloc[0]), '%d')
        for r in g.itertuples():
            for c, col in (('hc3', r.rej_hc3), ('signed', r.rej_signed), ('positive', r.rej_positive), ('diff', r.hc3_minus_signed), ('se', r.hc3_minus_signed_se)):
                out('t3.%s.%d.%s' % (tag, r.n, c), col)
                if c in ('hc3', 'signed'): out('t3.%s.%d.%s2' % (tag, r.n, c), col, '%.2f')
        out('t3.%s.maxse' % tag, g.rej_hc3_se.max())


def real():
    d = R('real_data'); g = d.set_index(['data', 'learner', 'method'])
    B = pd.DataFrame([g.loc[(nm, ln, base(ln))].rename((nm, ln)) for nm in SETS for ln in LEARN])
    A = pd.DataFrame([g.loc[(nm, ln, alt(ln))].rename((nm, ln)) for nm in SETS for ln in LEARN])
    out('r.splits', int(d.splits.max()), '%d'); out('r.nbelow', int((B.se_vs_ols < 1).sum()), '%d'); out('r.ncomb', len(B), '%d'); out('r.medse', B.se_vs_ols.median())
    out('r.medb', B.hidden_share_blocks.median(), '%.4f'); out('r.meda', A.hidden_share_blocks.median(), '%.4f')
    out('r.medb100', 100 * B.hidden_share_blocks.median(), '%.2f'); out('r.meda100', 100 * A.hidden_share_blocks.median(), '%.2f')
    both = pd.concat([B.assign(lab='baseline'), A.assign(lab='alternative')]); m = both.hidden_share_blocks.idxmin(); row = both.loc[m]
    row = row.iloc[int(np.argmin(row.hidden_share_blocks.values))] if isinstance(row, pd.DataFrame) else row
    out('r.neg.who', '%s/%s/%s' % (m[0], m[1], row.lab)); out('r.neg.value', row.hidden_share_blocks); out('r.neg.se', row.hidden_share_blocks_se); out('r.nneg', int((both.hidden_share_blocks < 0).sum()), '%d')
    s = g.loc[('smoking', 'sb')]
    for me in s.index:
        if me != 'ols': out('r.smoking.sb.%s' % me, '%.3f (%.3f)' % (s.loc[me].hidden_share_blocks, s.loc[me].hidden_share_blocks_se))
    nout = 0
    for nm in SETS:
        o = g.loc[(nm, 'rf', 'ols')].estimate; b = B.loc[nm].estimate; a = A.loc[nm].estimate; outside = not (b.min() <= o <= b.max()); nout += outside
        for k, v in (('ols', o), ('bmin', b.min()), ('bmax', b.max()), ('amin', a.min()), ('amax', a.max())): out('r.t13.%s.%s' % (nm, k), v)
        out('r.t13.%s.rb' % nm, 100 * B.loc[nm].hidden_share_blocks.median(), '%.2f'); out('r.t13.%s.ra' % nm, 100 * A.loc[nm].hidden_share_blocks.median(), '%.2f')
        out('r.t13.%s.outside' % nm, int(outside), '%d')
        out('r.t13.%s.olsall' % nm, float(np.ptp(d[(d.data == nm) & (d.method == 'ols')].estimate)), '%.2g')
    out('r.nout', int(nout), '%d')
    h = g.loc[('housing', 'nn')]; o = h.loc['ols']
    out('r.h.n', '506'); out('r.h.sq', h.loc['convS'].hidden_share_blocks); out('r.h.sqse', h.loc['convS'].hidden_share_blocks_se)
    out('r.h.ti', h.loc['convT'].hidden_share_blocks); out('r.h.tise', h.loc['convT'].hidden_share_blocks_se); out('r.h.se', h.loc['convS'].se_vs_ols)
    out('r.h.pos', h.loc['convS'].se_corrected / o.se); out('r.h.ow', h.loc['onewayS'].se_vs_ols); out('r.h.ols', abs(o.estimate)); out('r.h.nn', abs(h.loc['convS'].estimate))
    for nm, tag in (('401k', 'a'), ('gifts', 'g')):
        four = [ln for ln in LEARN if ln != 'lasso']
        out('r.%s.sq' % tag, np.mean([g.loc[(nm, ln, 'convS')].se_vs_ols for ln in four])); out('r.%s.ti' % tag, np.mean([g.loc[(nm, ln, 'convT')].se_vs_ols for ln in four]))
    if os.path.exists('results/real_shape.csv'):
        s = R('real_shape').set_index('data').loc['gifts']; out('r.g.zero', 100 * s.share_at_minimum, '%.0f'); out('r.g.low', s.skewness_low, '%.2f'); out('r.g.high', s.skewness_high, '%.2f')


def selector():
    for d in json.load(open('results/unstable_selector.json'))['true_sd']:
        k = 's.%s.%s' % (('%g' % d['c0']).replace('0.', ''), ('%g' % d['nominal']).replace('.', 'p'))
        out(k + '.hc3', d['size_hc3_limit'], '%.2f'); out(k + '.true', d['size_true_sd'], '%.2f')
        if d['nominal'] == 5: out('s.%s.vtrue' % ('%g' % d['c0']).replace('0.', ''), d['var_true'], '%.3f')


def compare():
    d = R('compare')
    for r in d.itertuples():
        k = 'c.%d.%s' % (r.n, r.design.replace(' ', '.'))
        out(k + '.reps', int(r.reps), '%d'); out(k + '.hc3', r.rej_hc3, '%.2f'); out(k + '.fold', r.rej_fold, '%.2f'); out(k + '.hc3se', r.rej_hc3_se, '%.2f'); out(k + '.foldse', r.rej_fold_se, '%.2f')
        out(k + '.mse', r.mse_vs_ols); out(k + '.msefold', r.mse_fold_vs_ols); out(k + '.len', r.length_vs_ols); out(k + '.lenfold', r.length_fold_vs_ols)
        if r.rej_signed == r.rej_signed:
            out(k + '.signed', r.rej_signed, '%.2f'); out(k + '.positive', r.rej_positive, '%.2f'); out(k + '.sdiff', r.signed_minus_hc3, '%.2f'); out(k + '.sdiffse', r.signed_minus_hc3_se, '%.2f')
            out(k + '.rho', 100 * r.ratio_block, '%.2f'); out(k + '.rhose', 100 * r.ratio_block_se, '%.2f'); out(k + '.fallback', r.fallback, '%.2f')
            out(k + '.rhosd', 100 * r.ratio_block_sd, '%.0f'); out(k + '.negative', r.negative, '%.0f')
        if isinstance(r.chosen, str) and r.chosen.startswith('quartiles'):
            for q, v in zip(('q1', 'q2', 'q3'), r.chosen.split()[1:]): out(k + '.' + q, v)
        elif isinstance(r.chosen, str):
            for item in r.chosen.split(): out(k + '.p' + item.split(':')[0].replace('0.', ''), item.split(':')[1].rstrip('%'))
    for r in R('compare_pairs').itertuples():
        out('cp.%d.%s.%s.%s' % (r.n, r.pair.split()[0], r.assignment, r.test), '%.2f (%.2f)' % (r.difference, r.se))
    g = d[~d.design.isin(['ols', 'true'])].copy(); g['learner'] = g.design.str.split().str[0]; g['training'] = g.design.str.split().str[1]
    for n, h in g.groupby('n'):           # ranges over the learners, and the cost of sequential training in per cent of the conventional MSE
        pv = h.pivot(index='learner', columns='training', values='mse_vs_ols'); cost = 100 * (pv.seq / pv.conv - 1)
        for ln, v in cost.items(): out('c.%d.%s.seqcost' % (n, ln), v, '%.0f')
        for ln, v in (100 * (pv.oneway / pv.conv - 1)).items(): out('c.%d.%s.owcost' % (n, ln), v, '%.0f')
        pf = h.pivot(index='learner', columns='training', values='mse_fold_vs_ols'); costf = 100 * (pf.seq / pv.conv - 1)     # centre of the fold-wise interval under sequential training
        for ln, v in costf.items(): out('c.%d.%s.seqfoldcost' % (n, ln), v, '%.0f')
        out('csf.%d.min' % n, costf.min(), '%.0f'); out('csf.%d.max' % n, costf.max(), '%.0f')
        out('cs.%d.min' % n, cost.min(), '%.0f'); out('cs.%d.max' % n, cost.max(), '%.0f')
        for asg, col, tag in (('conv', 'rej_hc3', 'chc'), ('seq', 'rej_fold', 'cfs'), ('seq', 'rej_hc3', 'chs'), ('oneway', 'rej_hc3', 'cho')):
            x = h[h.training == asg][col]; out('%s.%d.min' % (tag, n), x.min(), '%.2f'); out('%s.%d.max' % (tag, n), x.max(), '%.2f')
    for reps, h in d.groupby('reps'): out('c.semax.%d' % reps, max(h.rej_hc3_se.max(), h.rej_fold_se.max(), h.rej_signed_se.max()), '%.2f')
    P = R('compare_pairs'); h = P[P.test == 'hc3']; out('cp.nhc3', len(h), '%d'); out('cp.nbig', int((h.difference.abs() > 2 * h.se).sum()), '%d')
    out('cp.big', ' '.join('%d/%s/%s' % (r.n, r.pair.split()[0], r.assignment) for r in h[h.difference.abs() > 2 * h.se].itertuples()).replace(' ', '_'))


def decomp():
    for f, tag in (('decomposition', 'd'), ('decomposition_6000', 'd6')):
        if not os.path.exists('results/%s.csv' % f): continue
        for r in R(f).itertuples():
            k = '%s.%s.%s' % (tag, r.learner, r.label[:3]); out(k + '.reps', int(r.reps), '%d'); out(k + '.rho', 100 * r.rho, '%.2f'); out(k + '.rhose', 100 * r.rho_se, '%.2f')
            for c in ('rej_conv', 'rej_fresh', 'conv_minus_fresh', 'conv_minus_fresh_se', 'conv_meanH', 'fresh_meanH', 'conv_true', 'fresh_true', 'predicted_excess'): out(k + '.' + c.replace('_', ''), getattr(r, c), '%.2f')
            for c in ('conv_EH_over_var', 'fresh_EH_over_var', 'var_ratio_conv_fresh', 'mse_conv_vs_ols', 'mse_fresh_vs_ols', 'conv_cvH', 'fresh_cvH', 'conv_corr', 'fresh_corr', 'conv_kurt', 'fresh_kurt'): out(k + '.' + c.replace('_', ''), getattr(r, c), '%.3f')
            for x in ('conv', 'fresh'):
                tr, mh, hc = getattr(r, x + '_true'), getattr(r, x + '_meanH'), getattr(r, 'rej_' + x)
                out(k + '.shape' + x, tr - 5, '%.2f'); out(k + '.level' + x, mh - tr, '%.2f'); out(k + '.noise' + x, hc - mh, '%.2f')
        g = R(f); out(tag + '.semax', max(max(100 * np.sqrt(x / 100 * (1 - x / 100) / n_) for x, n_ in zip(g[c], g.reps)) for c in ('rej_conv', 'rej_fresh')), '%.2f')
        a = R(f + '_average' if tag == 'd' else 'decomposition_average_6000')
        for r in a.itertuples():
            k = '%sa.%s' % (tag, r.row[:3]); out(k + '.reps', int(r.reps), '%d')
            out(k + '.repsfmt', '{:,}'.format(int(r.reps)))
            for c in a.columns:
                if c in ('row', 'reps', 'learners'): continue
                v = getattr(r, c); out(k + '.' + c.replace('_', ''), 100 * v if c.startswith('rho') else v, '%.3f' if any(x in c for x in ('EH', 'cvH', 'corr', 'kurt', '_ratio')) else '%.2f')
            one = 0.0 if r.row == 'difference' else 1.0            # per cent by which a ratio exceeds one (differences: in per cent)
            for c, nm in (('var_ratio_conv_fresh', 'varpct'), ('EH_over_var_conv', 'EHpctconv'), ('EH_over_var_fresh', 'EHpctfresh'), ('EH_over_var_conv_vs_fresh', 'EHpctgap'), ('score_ratio_conv_fresh', 'scorepct'), ('meanH_ratio_conv_fresh', 'Hpct')):
                out(k + '.' + nm, 100 * (getattr(r, c) - one), '%.1f'); out(k + '.' + nm + 'se', 100 * getattr(r, c + '_se'), '%.1f')
            if r.row != 'difference': out(k + '.predrate', 5 + r.predicted_excess, '%.2f')


if __name__ == '__main__':
    for s in sys.argv[1:] or ('t3', 'real', 'selector', 'compare', 'decomp'):
        try: globals()[s]()
        except FileNotFoundError as e: print('# missing input for %s: %s' % (s, e.filename), file=sys.stderr)
