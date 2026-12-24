"""Section 4.1: the variance ledger for a general linear smoother, checked for kernel ridge regression with a fixed penalty on log labels of the true errors.
Compares the hidden share from the products of leave-one-out influences (Theorem 2) with zeta^2 S2/(1+eta^2 S1), where S1 and S2 are the two sums in the text.
Writes results/linear_smoother.csv; about half a minute."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[v]='1'
import sys, numpy as np, pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import dgp as DG
def errors(rng,n): return (rng.chisquare(3,n)-3)/6**.5
def check(lam,const,R=250,draws=4,n=400,p=5,K=5,seed=11):
    rng=np.random.default_rng(seed); U=errors(rng,2000000); h=np.log(U*U+.01); m0,eta2,zeta=h.mean(),h.var(),(U*h).mean(); out=[]
    for r in range(R):
        X=DG.ar(rng,n,p); v=np.ones(n) if const else DG.sigma2('multi',X); H=np.c_[np.ones(n),X]; a=H@np.linalg.solve((H/v[:,None]).T@H/n,np.eye(p+1)[1]); fold=rng.permutation(np.arange(n)%K); D2=((X[:,None]-X[None])**2).sum(-1); G=np.exp(-D2/np.median(D2)); L=np.zeros((n,n))
        for k in range(K):      # mean of the training labels plus kernel ridge smoother of the centred labels
            te,tr=np.flatnonzero(fold==k),np.flatnonzero(fold!=k); N=len(tr); A=np.linalg.solve(G[np.ix_(tr,tr)]+lam*N*np.eye(N),G[np.ix_(tr,te)]).T; L[np.ix_(te,tr)]=A+(1-A.sum(1,keepdims=True))/N
        w=a*a/v; w/=w.sum(); q=np.sqrt(w)*np.sign(a); S1=(w*(L**2).sum(1)).sum(); S2=q@(L*L.T)@q
        for _ in range(draws):
            U=errors(rng,n); h=np.log(U*U+.01)-m0; psi=a*np.exp(-(L@(np.log(v)+h)))*np.sqrt(v)*U; E=psi[:,None]*(1-np.exp(L*h[None])); out.append([(E*E.T).sum(),(psi**2).sum(),S1,S2])      # E[i,j]: influence of j on the score of i
    O=np.array(out); g=O[:,0].mean()/O[:,1].mean(); J=(O[:,0]-g*O[:,1])/O[:,1].mean(); return dict(penalty=lam,variance='constant' if const else 'varying',complexity_noise=O[:,2].mean(),complexity_feedback=O[:,3].mean(),share_simulated=100*g,share_se=100*J.std()/len(J)**.5,share_formula=100*zeta**2*O[:,3].mean()/(1+eta2*O[:,2].mean()))
if __name__=='__main__': d=pd.DataFrame([check(l,c) for l in (.1,.01,.001) for c in (True,False)]); d.to_csv('results/linear_smoother.csv',index=False,float_format='%.4g'); print(d.round(4).to_string(index=False))
