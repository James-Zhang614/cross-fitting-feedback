"""Prints the rows of the paper's tables and the small data files behind its figures from the CSV files in results/.
usage: python tables.py pilot|growth|ledger|main|learn|averages|corr|diffs|robust|path|checks|real"""
import sys, numpy as np, pandas as pd
R=lambda f:pd.read_csv('results/%s.csv'%f)
def ps(m,s,d=2): return '%.*f (%.*f)'%(d,m,d,s)
def pilot():
    d=R('pilot'); D=['Own sample','Reciprocal pairs','Cycle','Conventional','Sequential','Fresh, three folds','Reciprocal, tilted','Cycle, tilted','Conventional, tilted','OLS','True weights']
    for q in D:
        g=d[d.design==q].set_index('law'); c=g.loc['chi2']; print(' & '.join([q]+['%.3f'%g.loc[l,'rej'] for l in('chi2','signs','normal')]+['%.3f'%c.rej_corrected,ps(c.pair_product,c.pair_product_se,3),'%.1f'%(100*c.hidden_share),'%.3f'%c.variance_over_hc3,'%.2f'%(100*c.sd),'%.3f'%c.mean_length]))
    print('max se',d.rej_se.max()); print(R('pilot_differences').round(4).to_string(index=False))
def growth():
    d=R('growing_sample'); m={'Own sample':'Own','Conventional':'Conventional','Ring':'Ring','One-way':'One-way','Sequential':'Sequential','Fresh data':'Fresh','Conventional, tilted':'Tilted','Conventional, log':'Log','True weights':'True'}; print('law,n,design,rej,se,rejc,sec,share,var')
    for r in d[d.design.isin(m)].itertuples(): print('%s,%d,%s,%.3f,%.3f,%.3f,%.3f,%.4f,%.3f'%(r.law,r.n,m[r.design],r.rej,r.rej_se,r.rej_corrected,r.rej_corrected_se,r.hidden_share,r.variance_vs_true))
def ledger():
    d=R('ledger'); print('law,cells,design,rej,share,sse,pshare,var,vse,pvar')
    for r in d[d.design.isin(['conv S','oneway S','conv T','conv L'])].itertuples(): print('%s,%d,%s,%.2f,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f'%(r.law,r.cells,r.design.replace(' ','_'),r.rej,r.hidden_share,r.hidden_share_se,r.predicted_share,r.variance_vs_true,r.variance_vs_true_se,r.predicted_variance))
NAME=dict(tree='Shallow tree',rf='Random forest',xgb='XGBoost',nn='Neural network',sb='Sandwich boosting',krr='Kernel ridge',lasso='Lasso',enet='Elastic net')
def sel(**k):
    d=R('learners'); d['tag']=d.tag.fillna('')
    for a,b in k.items(): d=d[d[a]==b]
    return d
def key(ln,d): return d.split(' ',1)[1]
def main(dgp='multi',law='chi2',n=400,p=5,tag=''):
    d=sel(dgp=dgp,law=law,n=n,p=p,tag=tag)
    for q in ('ols','true'): r=d[d.design==q].sort_values('reps').iloc[-1]; print(q,ps(r.rej,r.rej_se),'var/ols',ps(r.variance_vs_ols,r.variance_vs_ols_se,3),'len/ols %.3f'%r.length_vs_ols,r.reps)
    print('learner & design & reps & rejection & variance vs ols & vs true & /HC3 & length vs ols & bias t')
    for ln in NAME:
        for r in d[(d.learner==ln)&~d.design.isin(['ols','true'])].itertuples(): print(' & '.join([ln,key(ln,r.design),str(r.reps),ps(r.rej,r.rej_se),ps(r.variance_vs_ols,r.variance_vs_ols_se,3),ps(r.variance_vs_true,r.variance_vs_true_se,3),'%.3f'%r.variance_over_hc3,'%.3f'%r.length_vs_ols,'%.1f'%(r.bias/r.bias_se)]))
def corr(tag='corr'):
    d=sel(tag=tag)
    print('learner design reps | rejection HC3, folds, blocks, single | share folds, blocks, single (%) | sd of estimated share folds, blocks, single')
    for r in d[~d.design.isin(['ols','true'])].itertuples(): print(r.learner,key(r.learner,r.design),r.reps,'|',ps(r.rej,r.rej_se),'%.2f %.2f %.2f'%(r.rej_corrected_folds,r.rej_corrected_blocks,r.rej_corrected_single),'|',ps(100*r.hidden_share_folds,100*r.hidden_share_folds_se,1),ps(100*r.hidden_share_blocks,100*r.hidden_share_blocks_se,1),ps(100*r.hidden_share_single,100*r.hidden_share_single_se,1),'| %.2f %.2f %.2f'%(r.estimated_share_sd_folds,r.estimated_share_sd_blocks,r.estimated_share_sd_single))
def diffs(tag=''):
    e=R('learner_differences'); e['tag']=e.tag.fillna(''); e=e[e.tag==tag]
    for (dgp,law,n,p),g in e.groupby(['dgp','law','n','p']):
        print('##',dgp,law,n,p); g=g.assign(q=[key(l,a)+' - '+(key(l,b) if ' ' in b else b) for l,a,b in zip(g.learner,g['first'],g.second)]); g=g.assign(v=[ps(m,s) for m,s in zip(g.difference,g.difference_se)]); print(g.pivot(index='learner',columns='q',values='v').reindex([l for l in NAME if l in set(g.learner)]).to_string())
def robust():
    d=R('learners'); d['tag']=d.tag.fillna(''); d=d[d.tag=='']
    for (dgp,law,n,p),g in d.groupby(['dgp','law','n','p']):
        r=g[g.design=='ols'].iloc[0]; t=g[g.design=='true'].iloc[0]; print('##',dgp,law,n,p,'reps',r.reps,'OLS',ps(r.rej,r.rej_se),'true',ps(t.rej,t.rej_se),'%.3f'%t.variance_vs_ols)
        for ln in NAME:
            h=g[g.learner==ln].set_index('design')
            if not len(h): continue
            N=[x for x in h.index if x.startswith(ln+' conv')][0][-1]; T='T' if N=='S' else 'D'; q=[h.loc['%s %s'%(ln,x)] for x in ('conv '+N,'oneway '+N,'fresh '+N,'conv '+T)]
            print(' & '.join([ln]+['%.1f'%x.rej for x in q]+['(%.1f)'%q[0].rej_se]+['%.3f'%x.variance_vs_ols for x in q]+['(%.3f)'%q[0].variance_vs_ols_se]))
def learn(dgp='multi',law='chi2',n=400,p=5,tag=''):
    """one line per learner: rejection rates, corrected test, hidden shares, variances relative to least squares"""
    d=sel(dgp=dgp,law=law,n=n,p=p,tag=tag); print('learner reps | rejection own conv ring oneway fresh dec | corrected conv | share conv, dec (%) | variance own conv ring oneway fresh dec')
    for ln in NAME:
        h=d[d.learner==ln].set_index('design')
        if not len(h): continue
        N=[x for x in h.index if x.startswith(ln+' conv')][0][-1]; T='T' if N=='S' else 'D'; X=['own '+N,'conv '+N,'ring '+N,'oneway '+N,'fresh '+N,'conv '+T]; g=lambda x,c:h[c].get('%s %s'%(ln,x),np.nan); c='conv '+N; t_='conv '+T
        print(ln,h.reps.max(),'|',' '.join('%.2f'%g(x,'rej') for x in X),'(%.2f)'%g(c,'rej_se'),'| %.2f |'%g(c,'rej_corrected_folds'),ps(100*g(c,'hidden_share_folds'),100*g(c,'hidden_share_folds_se'),1),ps(100*g(t_,'hidden_share_folds'),100*g(t_,'hidden_share_folds_se'),1),'|',' '.join('%.3f'%g(x,'variance_vs_ols') for x in X))
    for q in ('ols','true'): r=d[d.design==q].sort_values('reps').iloc[-1]; print(q,ps(r.rej,r.rej_se),'variance/ols %.3f'%r.variance_vs_ols)
def averages(tag=''):
    d=R('learner_averages'); d['tag']=d.tag.fillna(''); d=d[d.tag==tag] if tag!='all' else d
    for k,g in d.groupby(['dgp','law','n','p','tag','learners','reps']): print(*k,'|','; '.join('%s %s'%(r.quantity,ps(r.value,r.se) if r.quantity.startswith('rej') else ps(r.value,r.se,3)) for r in g.itertuples()))
def predicted():
    """hidden share of conventional training: measured, and predicted from the instability of the learned weights and the correlation between label and error"""
    d=R('learners'); d=d[d.predicted_share.notna()]; print('design,law,n,p,tag,learner,reps,instability,predicted,share,share_se,rej,rej_se')
    for r in d.itertuples(): print('%s,%s,%d,%d,%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f'%(r.dgp,r.law,r.n,r.p,'' if r.tag!=r.tag else r.tag,r.learner,r.reps,r.instability,r.predicted_share,r.hidden_share_folds,r.hidden_share_folds_se,r.rej,r.rej_se))
def path():
    d=R('learners'); d=d[d.tag.notna()&(d.tag!='')&~d.design.isin(['ols','true'])]
    print('learner,tag,design,reps,rej,se,var,varse,share,sharese,rejcorr')
    for r in d.itertuples(): print('%s,%s,%s,%d,%.2f,%.2f,%.3f,%.3f,%.4f,%.4f,%.2f'%(r.learner,r.tag,key(r.learner,r.design).replace(' ','_'),r.reps,r.rej,r.rej_se,r.variance_vs_ols,r.variance_vs_ols_se,r.hidden_share_folds,r.hidden_share_folds_se,r.rej_corrected_folds))
def checks(): print(R('checks')[['check','value','design','rej','rej_se','rej_corrected','variance_vs_true','hidden_share','sd','estimated_share_sd']].round(4).to_string(index=False))
def real():
    print(R('real_data_sets').to_string(index=False)); d=R('real_data'); print('data learner method | estimate (sd over splits) | se, corrected se | se/ols | hidden share %: folds, blocks, single')
    for r in d.itertuples():
        if r.method!='ols' or r.learner=='rf': print(r.data,r.learner,r.method,'| %.4f (%.4f) | %.4f %.4f | %.3f |'%(r.estimate,r.estimate_sd,r.se,r.se_corrected,r.se_vs_ols),ps(100*r.hidden_share_folds,100*r.hidden_share_folds_se,1),ps(100*r.hidden_share_blocks,100*r.hidden_share_blocks_se,1),ps(100*r.hidden_share_single,100*r.hidden_share_single_se,1))
def robusttab():
    """Table 4: averages over the learners of each setting"""
    d=R('learner_averages'); d['tag']=d.tag.fillna(''); l=R('learners'); l['tag']=l.tag.fillna(''); print('setting | learners reps | rejection ls true conv oneway fresh dec corrected | conv-fresh conv-oneway conv-dec | share conv of rf, xgb | variance conv oneway dec | ratio oneway/conv dec/conv')
    for k,g in d[d.tag.isin(['','most replications'])].groupby(['dgp','law','n','p','tag','learners','reps'],sort=False):
        q=g.set_index('quantity'); v=lambda x:q.value.get(x,np.nan); e=lambda x:q.se.get(x,np.nan); b=l[(l.dgp==k[0])&(l.law==k[1])&(l.n==k[2])&(l.p==k[3])&(l.tag=='')]; o=[b[b.design==x].sort_values('reps').rej.iloc[-1] for x in ('ols','true')]
        print(*k[:5],'|',k[5],k[6],'|',' '.join('%.2f'%x for x in o+[v('rej '+x) for x in ('conv','oneway','fresh','dec','corrected conv')]),'(%.2f)'%e('rej conv'),'|',ps(v('rej conv - fresh'),e('rej conv - fresh')),ps(v('rej conv - oneway'),e('rej conv - oneway')),ps(v('rej conv - dec'),e('rej conv - dec')),'|',' '.join(ps(100*x.hidden_share_folds,100*x.hidden_share_folds_se,1) for ln in ('rf','xgb') for x in b[b.design==ln+' conv S'].itertuples()),'|',' '.join('%.3f'%v('variance '+x) for x in ('conv','oneway','dec')),'(%.3f)'%e('variance conv'),'| %.3f %.3f'%(v('variance oneway')/v('variance conv'),v('variance dec')/v('variance conv')))
def reciprocity():
    """sum of the products of the two influences of a pair of blocks, relative to the sum of their squares"""
    d=R('learners'); d=d[d.tag.astype(str).str.startswith('recip')&d.reciprocity.notna()]
    for r in d.itertuples(): print(r.learner,r.tag,'%.3f'%r.reciprocity,'share %.2f%%'%(100*r.hidden_share_blocks))
def growthfig():
    """data behind Figure 2"""
    d=R('growing_sample'); m={'Conventional':'Conventional','Ring':'Ring','One-way':'One-way','Conventional, tilted':'Tilted'}; print('law,n,design,rej,se,rejc,sec')
    for r in d[d.design.isin(m)&d.law.isin(['chi2','signs'])].itertuples(): print('%s,%d,%s,%.2f,%.3f,%.2f,%.3f'%(r.law,r.n,m[r.design],r.rej,r.rej_se,r.rej_corrected,r.rej_corrected_se))
def ledgerfig():
    """data behind Figure 3 and the bins in Figure 4"""
    d=R('ledger'); print('law,cells,design,rej,share,pshare,var,pvar')
    for r in d[d.design.isin(['conv S','conv T'])&~d.law.isin(['t4','t8'])].itertuples(): print('%s,%d,%s,%.2f,%.3f,%.3f,%.3f,%.3f'%(r.law,r.cells,r.design.replace(' ','_'),r.rej,r.hidden_share,r.predicted_share,r.variance_vs_true,r.predicted_variance))
def complexfig():
    """data behind Figure 4: learners of squared residuals with chi2 errors and n=400"""
    d=R('learners'); d['tag']=d.tag.fillna(''); one=(d.dgp=='pilot')&(d.law=='chi2')&(d.n==400)&(d.tag==''); d['tag']=np.where(one,'onefeature',d.tag); d=d[(one|(d.dgp=='multi')&(d.law=='chi2')&(d.n==400)&(d.p==5))&~d.tag.isin(['corr','insample','many'])&~d.tag.str.startswith('recip')&d.learner.isin(['tree','rf','xgb','nn','sb'])]
    f=lambda x,k:'' if x!=x else '%.*f'%(k,x); print('learner,setting,design,var,varse,share,sharese,nu')
    for r in d.itertuples():
        q=key(r.learner,r.design).replace(' ','_') if ' ' in r.design else ''
        if q in('conv_S','conv_T','oneway_S'): print('%s,%s,%s,%.4f,%.4f,%s,%s,%s'%(r.learner,r.tag or {'rf':'leaf10','xgb':'rounds60'}.get(r.learner,'default'),q,r.variance_vs_ols,r.variance_vs_ols_se,f(100*r.hidden_share_folds,2),f(100*r.hidden_share_folds_se,2),f(r.instability,4)))
def realfig():
    """data behind the figure on the real regressions: standard errors relative to least squares and hidden shares (per cent, from blocks), averages over random divisions"""
    d=R('real_data'); print('data,learner,conv,oneway,dec,corrected,share,share_se,share_dec,share_dec_se')
    for nm in R('real_data_sets').data:
        for ln in ('rf','xgb','nn','sb','lasso'):
            g=d[(d.data==nm)&(d.learner==ln)].set_index('method'); N,T=('L','D') if ln=='lasso' else ('S','T'); a,b,c,o=g.loc['conv'+N],g.loc['oneway'+N],g.loc['conv'+T],g.loc['ols']
            print('%s,%s,%.3f,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%.1f'%(nm,ln,a.se_vs_ols,b.se_vs_ols,c.se_vs_ols,a.se_corrected/o.se,100*a.hidden_share_blocks,100*a.hidden_share_blocks_se,100*c.hidden_share_blocks,100*c.hidden_share_blocks_se))
def estimates():
    """slopes in the original data, relative shift against least squares in units of its standard error"""
    d=R('real_data')
    for nm in R('real_data_sets').data:
        o=d[(d.data==nm)&(d.method=='ols')].iloc[0]; g=d[(d.data==nm)&d.method.isin(['convS','convL','convT','convD'])]; print(nm,'ols %.4f (%.4f)'%(o.estimate,o.se),' '.join('%s-%s %.4f (%.4f) shift %.1f'%(r.learner,r.method[-1],r.estimate,r.se,(r.estimate-o.estimate)/o.se) for r in g.itertuples()))
if __name__=='__main__':
    a=sys.argv[1:]; f=globals()[a[0]]; f(*[x if i in(0,1,4) else int(x) for i,x in enumerate(a[1:])]) if len(a)>1 else f()
