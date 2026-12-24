"""Real regressions. Step 1 (prep): write features, regressors, fitted variances and standardized residuals. Step 2 (analyse): estimates, standard errors and the
hidden share of the variance over random fold assignments. The data ship with the Python package wooldridge."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[v]='1'
import sys, time, json, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import mlexp as M, learners as LR
SPEC={ # name: (data set, outcome, regressors with the one of interest first, row filter)
 '401k':('401ksubs','nettfa',['inc','age','agesq','male','e401k'],lambda d:d.fsize==1),
 'smoking':('smoke','cigs',['educ','lincome','lcigpric','age','agesq','restaurn'],None),
 'wage1976':('wage1','wage',['educ','exper','expersq','tenure','female','nonwhite'],None),
 'women1975':('mroz','wage',['educ','exper','expersq','age','kidslt6'],lambda d:d.inlf==1),
 'earnings':('fringe','annearn',['educ','exper','tenure','male','white','union'],None),
 'wage1976m':('card','wage',['educ','exper','expersq','black','south','smsa'],None),
 'housing':('hprice2','price',['nox','crime','rooms','dist','radial','proptax','stratio','lowstat'],None),
 'gifts':('charity','gift',['mailsyear','resplast','weekslast','propresp','giftlast','avggift'],None)}
def load(nm):
    import wooldridge as w
    f,y,x,sel=SPEC[nm]; d=w.data(f); d=d[sel(d)] if sel is not None else d; d=d[[y]+x].dropna().astype(float); return d[y].to_numpy(),d[x].to_numpy(),x
class Real:
    def __init__(s,y,R,rng=None):
        s.n=len(y); s.R=(R-R.mean(0))/R.std(0); s.X=s.R; s.y=y/y.std(); s.H=np.c_[np.ones(s.n),s.R]; s.te=np.arange(s.n); f=np.arange(s.n)*(M.K*M.BL)//s.n; s.block=f if rng is None else rng.permutation(f); s.fold=s.block//M.BL; s._K=s._B=s._Q=None
    gram=M.Data.gram; basis=M.Data.basis; quad=M.Data.quad
def prep(nm):
    y,R,x=load(nm); D=Real(y,R); tr=np.arange(D.n); v=M.variance('rf','D',D,tr,1)[:D.n]; H=D.H; w=1/v; b=np.linalg.solve(H.T@(H*w[:,None]),H.T@(w*D.y)); z=(D.y-H@b)/np.sqrt(v); z=(z-z.mean())/z.std()
    np.savez_compressed('out/real_%s.npz'%nm,X=D.X,R=D.R,v=v,z=z,y=D.y); q=dict(data=nm,outcome=SPEC[nm][1],regressor=x[0],n=D.n,regressors=R.shape[1],skewness=(z**3).mean(),kurtosis=(z**4).mean(),sd_log_variance=np.log(v).std()); print(q,flush=True); return q
def split(a):
    """one random division into folds: estimate, HC3 variance and corrections (whole folds, blocks, single observations) for least squares, conventional and one-way training with
    the learner's natural label, and conventional training with the decorrelated label"""
    nm,ln,s=a; y,R,_=load(nm); D=Real(y,R,np.random.default_rng([77,s])); K=M.K; G=K*M.BL; n=D.n; o={}; H=D.H
    M0=np.linalg.inv(H.T@H); bo=M0@(H.T@D.y); u=(D.y-H@bo)/(1-((H@M0)*H).sum(1)); o['ols']=(bo[1],((H@M0[:,1]*u)**2).sum(),0.,0.,0.)
    N=M.NATURAL[ln]; dec='T' if N=='S' else 'D'; ch={}; lo={}; conv=M.SETS['conv']
    def est(fo,lab,drop=None):
        if drop is not None and drop//M.BL not in fo: drop=None
        key=(tuple(sorted(fo)),lab,drop)
        if key not in ch:
            tr=np.flatnonzero(np.isin(D.fold,fo)&(D.block!=(-1 if drop is None else drop))); v=None
            if lab in 'TD':       # first stage out of fold, as in mlexp.py
                v=np.empty(n)
                for f in fo: q=D.fold==f; v[q]=est([j for j in fo if j!=f],'S' if lab=='T' else 'L',drop)[n:][q]
                v=v[tr]
            l={} if ln in('rf','krr') and lab==N and drop is None and len(fo)==K-1 and n<=1000 else None     # n x N matrices: small samples only
            ch[key]=M.variance(ln,lab,D,tr,s*100+sum(1<<j for j in fo),v,l)
            if l: lo[key[0]]=(tr,l['s'].astype('f4'))
        return ch[key]
    for des,lab in (('conv',N),('oneway',N),('conv',dec)):
        w=np.empty(n)
        for k in range(K): i=D.fold==k; w[i]=1/est(M.SETS[des](k),lab)[:n][i]
        A=H*w[:,None]; V=np.linalg.inv(H.T@A); b=V@(A.T@D.y); r=D.y-H@b; c=(H@V[:,1])*r/(1-((H@V)*H).sum(1)*w); g=np.zeros(3)
        if des=='conv':
            d=np.zeros((K,K)); B=np.zeros((G,G))
            for k in range(K):
                i=np.flatnonzero(D.fold==k)
                for m in range(K):
                    if m!=k: d[k,m]=c[i]@(w[i]-1/est([j for j in range(K) if j not in(k,m)],lab)[i])
                for m in range(G):
                    if m//M.BL!=k: B[:,m]+=np.bincount(D.block[i],c[i]*(w[i]-1/est(conv(k),lab,m)[i]),G)
            g[:]=(d*d.T).sum(),(B*B.T).sum(),np.nan
            if lab==N and lo:
                Q=np.zeros((n,n),'f4')
                for k in range(K): i=np.flatnonzero(D.fold==k); tr,sl=lo[tuple(conv(k))]; Q[np.ix_(i,tr)]=c[i][:,None]*(w[i][:,None]-1/sl[i])
                g[2]=float(np.einsum('ij,ji->',Q,Q,dtype=float))
        o[des+lab]=(b[1],((c*w)**2).sum(),*g)
    return nm,ln,s,o
def analyse(names,lrn,S):
    LR.build(); t=time.time(); jobs=[(nm,ln,s) for nm in names for ln in lrn for s in range(S)]; rows=[]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        for nm,ln,s,o in ex.map(split,jobs): rows+=[dict(data=nm,learner=ln,split=s,method=k,b=v[0],v=v[1],folds=v[2],blocks=v[3],single=v[4]) for k,v in o.items()]
    d=pd.DataFrame(rows); d.to_csv('out/real_splits.csv',index=False); print('%.0fs'%(time.time()-t)); return d
if __name__=='__main__':
    names=list(SPEC)
    os.makedirs('results',exist_ok=True); pd.DataFrame([prep(nm) for nm in names]).to_csv('results/real_data_sets.csv',index=False,float_format='%.5g')
    d=analyse(names,['rf','xgb','nn','sb','lasso'],int(sys.argv[1]) if len(sys.argv)>1 else 20)
