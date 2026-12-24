"""Learners for the conditional variance function, with one interface.
fit(name, label, X, r, tr, seed) returns sigma2-hat at every row of X, trained on the rows tr only; r holds the training residuals.
Labels: 'S' squared residual, 'L' log squared residual, 'D' decorrelated log squared residual log(e^2+d) - b z."""
import ctypes, os, subprocess, numpy as np
from scipy.linalg import lapack
HERE=os.path.dirname(os.path.abspath(__file__)); LIB=os.path.join(HERE,'libmlw.so')
def build():
    c=os.path.join(HERE,'mlw.c')
    if not os.path.exists(LIB) or os.path.getmtime(LIB)<os.path.getmtime(c):
        subprocess.run(['gcc','-O3','-march=native','-ffast-math','-shared','-fPIC','-o',LIB,c,'-lm'],check=True)
_L=None
def lib():
    global _L
    if _L is None: _L=ctypes.CDLL(LIB)
    return _L
P=lambda a: a.ctypes.data_as(ctypes.c_void_p); I=ctypes.c_int; D=ctypes.c_double; U=ctypes.c_uint64
def _ix(tr): return np.ascontiguousarray(tr,np.int32)
def forest(X,t,tr,ntree=200,mtry=None,minleaf=5,maxdepth=30,boot=1,seed=0,trees=False,te=None):
    X=np.ascontiguousarray(X,float); n,p=X.shape; te=_ix(np.arange(n) if te is None else te); tr=_ix(tr); out=np.empty(len(te)); t=np.ascontiguousarray(t,float)
    tp=np.empty((ntree,len(te))) if trees else None; ib=np.empty((ntree,len(tr)),np.uint8) if trees else None
    lib().rf(P(X),I(n),I(p),P(t),I(len(tr)),P(tr),I(len(te)),P(te),I(ntree),I(mtry or max(1,p//3)),I(minleaf),I(maxdepth),I(boot),U(seed),P(out),P(tp) if trees else None,P(ib) if trees else None)
    return (out,tp,ib) if trees else out
def net(X,t,tr,loss,H=16,epochs=120,lr=0.01,wd=1.0,seed=0,trace=None,te=None):
    X=np.ascontiguousarray(X,float); n,p=X.shape; te=_ix(np.arange(n) if te is None else te); tr=_ix(tr); out=np.empty(len(te)); t=np.ascontiguousarray(t,float)
    lib().mlp(P(X),I(n),I(p),P(t),I(len(tr)),P(tr),I(len(te)),P(te),I(H),I(epochs),D(lr),D(wd),I(loss),U(seed),P(out),None if trace is None else P(trace)); return out
def enet(Z,t,tr,alpha=1.0,nl=30,lmin=0.01,nf=5,seed=0,coef=False,te=None):
    Z=np.ascontiguousarray(Z,float); n,p=Z.shape; te=_ix(np.arange(n) if te is None else te); tr=_ix(tr); out=np.empty(len(te)); t=np.ascontiguousarray(t,float); cf=np.empty(p); info=np.empty(3)
    lib().enet_cv(P(Z),I(n),I(p),P(t),I(len(tr)),P(tr),I(len(te)),P(te),D(alpha),I(nl),D(lmin),I(nf),U(seed),P(out),P(cf),P(info)); return (out,cf,info) if coef else out
def krr(X,t,tr,lams=(1e-3,1e-2,3e-2,1e-1,3e-1,1.),K=None,full=False,te=None):
    """Gaussian kernel ridge regression, median-distance bandwidth, penalty lam*n chosen by exact leave-one-out error"""
    if K is None: K=gram(X)
    n=len(tr); A=K[np.ix_(tr,tr)]; mu=t.mean(); y=t-mu; best=None
    for lam in lams:
        c,info=lapack.dpotrf(A+lam*n*np.eye(n),lower=1); inv,info=lapack.dpotri(c,lower=1); inv=np.tril(inv)+np.tril(inv,-1).T; al=inv@y; d=np.diag(inv); e=np.mean((al/d)**2)
        if best is None or e<best[0]: best=(e,lam,al,d,inv)
    f=mu+(K[:,tr] if te is None else K[np.ix_(te,tr)])@best[2]; return (f,best) if full else f
def gram(X):
    Z=(X-X.mean(0))/X.std(0); g=(Z*Z).sum(1); D2=np.maximum(g[:,None]+g[None]-2*Z@Z.T,0); h=np.median(D2[np.triu_indices(len(Z),1)]); return np.exp(-D2/h)
def spline_basis(X,q=6,pen=1.0):
    """additive cubic B-spline basis (q functions per column plus a constant) with a second-difference penalty"""
    from scipy.interpolate import BSpline
    cols=[np.ones((len(X),1))]; Q=1+q*X.shape[1]; Pm=np.zeros((Q,Q)); D2=np.diff(np.eye(q),2,axis=0)
    for j in range(X.shape[1]):
        x=X[:,j]; lo,hi=np.quantile(x,[.01,.99]); lo,hi=(lo,hi) if hi>lo else (x.min(),x.max()+(x.max()==x.min())); u=np.clip((x-lo)/(hi-lo),0,1); h=1/(q-3); kn=np.linspace(-3*h,1+3*h,q+4)
        B=BSpline.design_matrix(np.clip(u,kn[3],kn[-4]),kn,3).toarray(); cols.append(B-B.mean(0)); a=1+j*q; Pm[a:a+q,a:a+q]=D2.T@D2
    B=np.hstack(cols); return B,pen*len(X)/q*0.05*Pm+1e-4*len(X)*np.eye(Q)
def sandwich(BP,xi2,e2,tr,M=100,step=0.1,nf=5,seed=0,info=None,te=None):
    B,Pm=BP; B=np.ascontiguousarray(B,float); n,q=B.shape; te=_ix(np.arange(n) if te is None else te); tr=_ix(tr); out=np.empty(len(te)); inf=np.empty(2)
    lib().sboost(P(B),I(n),I(q),P(np.ascontiguousarray(Pm,float)),P(np.ascontiguousarray(xi2,float)),P(np.ascontiguousarray(e2,float)),I(len(tr)),P(tr),I(len(te)),P(te),I(M),D(step),I(nf),U(seed),P(out),P(inf))
    if info is not None: info[:]=inf
    return 1/(out*out)      # weights are s^2
def xgbfit(X,t,tr,objective,rounds=60,depth=2,eta=0.1,mcw=10,seed=0,te=None,**kw):
    import xgboost as xgb
    prm=dict(objective=objective,max_depth=depth,eta=eta,min_child_weight=mcw,nthread=1,tree_method='exact' if len(tr)<=1000 else 'hist',base_score=float(t.mean()),seed=int(seed)%2**31,verbosity=0); prm.update(kw)
    return xgb.train(prm,xgb.DMatrix(X[tr],label=t,nthread=1),rounds).predict(xgb.DMatrix(X if te is None else X[te],nthread=1)).astype(float)
