"""Prints the numbers of every table of the paper, row by row and rounded as in the paper, from the CSV files in results/.
usage: python paper_tables.py [labels pilot learners robust data growth ledger pilotchannel checks tree ...]      add --hash for one checksum per table instead of the rows"""
import sys, hashlib, numpy as np, pandas as pd
R=lambda f:pd.read_csv('results/%s.csv'%f)
def f(x,k=2):
    s='%.*f'%(k,x); return s[1:] if s.startswith('-') and float(s)==0 else s
nz=lambda x,k:f(x,k).replace('0.','.',1)           # without the leading zero
def labels():
    d=R('labels').set_index('law')
    for l in ('Normal','t, 8 d.f.','t, 4 d.f.','chi2, 10 d.f.','chi2, 3 d.f.','chi2, 1 d.f.','Log-normal, s=0.5','Log-normal, s=1'):
        r=d.loc[l]; k=1 if r.sq_eta2>100 and np.isfinite(r.sq_eta2) else 2; g=lambda x,k=2:'inf' if np.isinf(x) else '0' if abs(x)<1e-9 else f(x,k); yield ' '.join([g(r.skewness),g(r.sq_eta2,k),g(r.sq_zeta2,k),g(r.log_eta2),g(r.log_zeta2),g(r.dec_eta2),'0',g(r.tilt_eta2),'0'])
def pilot():
    d=R('pilot'); P={'Reciprocal pairs','Cycle','Conventional','Sequential','Fresh, three folds'}; Z={'Cycle','Sequential','Fresh, three folds'}
    for q in ('Own sample','Reciprocal pairs','Cycle','Conventional','Sequential','Fresh, three folds','Reciprocal, tilted','Conventional, tilted','OLS','True weights'):
        g=d[d.design==q].set_index('law'); c=g.loc['chi2']; o=[f(c.rej)]+([f(c.rej_corrected)] if q in('Reciprocal pairs','Conventional') else [])+[f(g.loc['signs','rej']),f(g.loc['normal','rej'])]
        if q in P: o.append(f(c.pair_product,3))
        if q in Z: o.append('0')
        elif q in P or 'tilted' in q: o.append(f(100*c.hidden_share,1))
        yield ' '.join(o+[nz(c.sd,4),nz(c.mean_length,3)])
NAME=('tree','rf','xgb','nn','sb','krr','lasso','enet')
def base():
    l=R('learners'); return l[(l.dgp=='multi')&(l.law=='chi2')&(l.n==400)&(l.p==5)&l.tag.isna()]
def av(k):
    a=R('learner_averages'); a=a[(a.dgp==k[0])&(a.law==k[1])&(a.n==k[2])&(a.p==k[3])&a.tag.isna()]; return a.set_index('quantity')
def learners():
    d=base()
    for ln in NAME:
        h=d[d.learner==ln].set_index('design'); N='S' if ln+' conv S' in h.index and ln in NAME[:5] else 'L'; T='T' if N=='S' else 'D'; g=lambda x,c:h.loc['%s %s'%(ln,x),c]
        yield ' '.join([f(g(x,'rej')) for x in ('own '+N,'conv '+N,'oneway '+N,'fresh '+N,'conv '+T)]+[f(100*g(x,c),1) for x in ('conv '+N,'conv '+T) for c in ('hidden_share_folds','hidden_share_folds_se')]+[f(g(x,'variance_vs_ols'),3) for x in ('conv '+N,'oneway '+N,'conv '+T)])
    a=av(('multi','chi2',400,5)); v=a.value; e=a.se; yield ' '.join([f(v['rej '+x]) for x in ('own','conv','oneway','fresh','dec')]+[f(100*x,1) for q in ('conv','dec') for x in (v['share '+q],e['share '+q])]+[f(v['variance '+x],3) for x in ('conv','oneway','dec')])
    o=d[d.reps==d[d.design=='ols'].reps.max()].drop_duplicates('design').set_index('design'); yield f(o.loc['ols','rej'])+' 1'; yield f(o.loc['true','rej'])+' '+f(o.loc['true','variance_vs_ols'],3)
SETTINGS=[('multi','chi2',400,5),('multi','signs',400,5),('multi','t4',400,5),('multi','lognormal',400,5),('multi','chi2',100,5),('multi','chi2',200,5),('multi','chi2',1600,5),('multi','chi2',400,100),('pilot','chi2',400,1),('real:smoking','boot',807,6),('real:wage1976','boot',526,6),('real:earnings','boot',616,6),('real:women1975','boot',428,5)]
def robust():
    l=R('learners'); l=l[l.tag.isna()]
    for k in SETTINGS:
        v=av(k).value; b=l[(l.dgp==k[0])&(l.law==k[1])&(l.n==k[2])&(l.p==k[3])]; o=b[b.reps==b.reps.max()]
        yield ' '.join([f(o[o.design==x].rej.iloc[0]) for x in ('ols','true')]+[f(v['rej '+x]) for x in ('conv','oneway','fresh','dec')]+[f(100*b[b.design==ln+' conv S'][c].iloc[0],1) for ln in ('rf','xgb') for c in ('hidden_share_folds','hidden_share_folds_se')]+[f(v['variance '+x]) for x in ('conv','oneway','dec')])
def data():
    for r in R('real_data_sets').itertuples(): yield ' '.join((['1976'] if r.data.startswith('wage1976') else ['1975'] if r.data=='women1975' else [])+[str(r.n),str(r.regressors),f(r.skewness,1)])
GROW=[('Own sample','rej'),('Conventional','rej'),('Conventional','rej_corrected'),('Ring','rej'),('One-way','rej'),('Sequential','rej'),('Fresh data','rej'),('Conventional, log','rej'),('Conventional, decor. log','rej'),('Conventional, tilted','rej'),('Fresh data, tilted','rej'),('True weights','rej')]
def growth():
    d=R('growing_sample'); d=d[d.law=='chi2']
    for q,c in GROW:
        g=d[d.design==q].set_index('n'); yield ' '.join([f(g.loc[n,c]) for n in (200,400,800,1600,3200,6400,12800)]+[('1' if q=='True weights' else f(g.loc[n,'variance_vs_true'])) for n in (200,1600,12800)])
def ledger():
    d=R('ledger'); d=d[d.design=='conv S'].set_index(['law','cells'])
    for l in ('chi2_10','chi2_3','ln0.5','chi2_1','ln1.0'): yield ' '.join(f(100*d.loc[(l,b),c],1) for b in (5,10,20,40,80) for c in ('predicted_share','hidden_share'))
def pilotchannel():
    d=R('pilot_channel').set_index(['n','variance','label'])
    for n,v in ((400,'0.2(1+x^2)'),(400,'constant'),(800,'0.2(1+x^2)'),(1600,'0.2(1+x^2)')):
        o=['0.2 1 2'] if v[0]=='0' else []
        for l in ('square','tilted'): a,b=[d.loc[(n,v,'%s, %s'%(l,w))] for w in ('true errors','pilot residuals')]; o+=[f(a.hidden_share,1),f(b.hidden_share,1),f(b.minus_true_errors),f(b.minus_true_errors_se)]
        yield ' '.join(o)
def checks():
    d=R('checks'); d['value']=d.value.astype(str); g=lambda c,v,q,x='rej':f(d[(d.check==c)&(d.value==str(v))&(d.design==q)][x].iloc[0])
    for k in (2,4,5,8,10,20): yield ' '.join([g('folds',k,'conv S'),g('folds',k,'conv S','rej_corrected')]+([g('folds',k,'oneway S')] if k==5 else [])+[g('folds',k,'conv T')])
    for k in (1,2,5,20): yield ' '.join(g('averaged splits',k,q) for q in ('conv S','oneway S','conv T'))
    c='skewness changes sign'
    for n in (400,1600): yield ' '.join([g(c,n,'conv S'),g(c,n,'conv S','rej_corrected'),g(c,n,'oneway S'),g(c,n,'conv T')])
    yield g(c,1600,[q for q in d[d.check==c].design.unique() if q.lower().startswith('conv') and q[-1] not in 'STLD'][0]); yield g(c,1600,'conv L')
    for w in ('normal critical value','random signs','Mammen multipliers','pairs within folds'): yield ' '.join(g('bootstrap, '+w,n,q) for q in ('conv S','oneway S') for n in (400,1600))
    for w in ('single observations','whole folds'): yield ' '.join(g('corrections, '+w,'K=5, n=%d'%n,'conv S') for n in (400,1600))
def tree():
    """the shallow tree with many data sets: one column per setting"""
    from statistics import NormalDist
    size=lambda r:200*NormalDist().cdf(-1.959963984540054/(1+r)**.5)-5
    l=R('learners'); l=l[(l.learner=='tree')&(l.tag=='many')]; e=R('learner_differences'); e=e[(e.learner=='tree')&(e.tag=='many')]; S=(('chi2',400),('chi2',1600),('signs',400)); ps=lambda m,s,k=2:'%s %s'%(f(m,k),f(s,k))
    H=[l[(l.law==a)&(l.n==n)].set_index('design') for a,n in S]; G=[e[(e.law==a)&(e.n==n)].set_index(['first','second']) for a,n in S]
    for x in ('true','tree fresh S','tree conv S','tree ring S','tree oneway S','tree conv T'): yield ' '.join(ps(h.rej[x],h.rej_se[x]) for h in H if x in h.index)
    for x,c in (('tree conv S','_folds'),('tree ring S','_direct'),('tree conv T','_folds')): yield ' '.join(ps(100*h['hidden_share'+c][x],100*h['hidden_share%s_se'%c][x],1) for h in H if x in h.index and h['hidden_share'+c][x]==h['hidden_share'+c][x])
    for a,b,c in (('tree ring S','tree oneway S','_direct'),('tree conv S','tree fresh S','_folds')):
        yield ' '.join(ps(g.difference[(a,b)],g.difference_se[(a,b)]) for g in G if (a,b) in g.index)
        yield ' '.join(ps(size(h['hidden_share'+c][a]),11.456*h['hidden_share%s_se'%c][a]) for h in H if a in h.index)
ALL=('labels','pilot','learners','robust','data','growth','ledger','pilotchannel','checks','tree')
if __name__=='__main__':
    a=[x for x in sys.argv[1:] if x!='--hash'] or ALL
    for t in a:
        try: r=list(globals()[t]())
        except Exception as x: print('##',t,'failed:',type(x).__name__,x); continue
        print('##',t,len(r),hashlib.sha256('\n'.join(r).encode()).hexdigest()[:16])
        if '--hash' not in sys.argv: print('\n'.join(r))
