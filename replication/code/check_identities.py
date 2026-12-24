"""Theorems 1 and 2 checked by a program of its own, with a learner that is neither linear in the weights nor local.
(a) Three folds, conventional training, kernel smoother of squared pilot residuals, leave-one-out refits that include the pilot regression:
    the direct covariance of the fold scores must equal the mean product of influences, and the corrected variance estimator must be unbiased.
(b) Three folds in a cycle: pairwise products have mean zero, the triple product equals tr(C^3)."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
def smooth(xt,yt,xs,drop=None):
    keep=np.ones(len(xt),bool)
    if drop is not None: keep[drop]=False
    xt,yt=xt[keep],yt[keep]; H=np.c_[np.ones(len(xt)),xt]; e2=(yt-H@np.linalg.lstsq(H,yt,rcond=None)[0])**2; k=np.exp(-.5*((xs[:,None]-xt[None])/.25)**2); return 1/np.maximum(k@e2/k.sum(1),.05)
def part_a(a):
    seed,R=a; g=np.random.default_rng(seed); n,K=36,3; m=n//K; f=np.repeat(np.arange(K),m); out=[]
    for _ in range(R):
        x=g.standard_normal(n); eps=np.sqrt(.2*(1+x*x))*(g.chisquare(3,n)-3)/6**.5; y=1+x+eps; w=np.empty(n); D=np.zeros((n,n))
        for k in range(K):
            i=np.flatnonzero(f==k); t=np.flatnonzero(f!=k); w[i]=smooth(x[t],y[t],x[i])
            for q,j in enumerate(t): D[i,j]=w[i]-smooth(x[t],y[t],x[i],q)      # change of the weights of fold k caused by observation j
        psi=x*w*eps; S=np.array([psi[f==k].sum() for k in range(K)]); Dp=(x*eps)[:,None]*D; out.append([(S.sum()**2-(S**2).sum())/n,(Dp*Dp.T).sum()/n,S.sum()**2/n,(psi**2).sum()/n])
    return np.array(out)
def part_b(a):
    seed,R=a; g=np.random.default_rng(seed); K,m,B=3,20,5; out=[]
    for _ in range(R):
        b=np.tile(np.repeat(np.arange(B),m//B),(K,1)); eps=(g.chisquare(1,(K,m))-1)/2**.5; A=np.zeros((K,B)); W=np.zeros((K,B))
        for k in range(K):
            for c in range(B): e=eps[k,b[k]==c]; A[k,c]=e.sum(); W[k,c]=1/max(np.mean(e**2),.05)
        S=[(A[k]*W[(k+1)%K]).sum() for k in range(K)]; C=np.einsum('kb,kc->bc',A,W)/K; out.append([S[0]*S[1],S[0]*S[1]*S[2],*C.ravel()])
    return np.array(out)
if __name__=='__main__':
    R=int(sys.argv[1]) if len(sys.argv)>1 else 8000
    with ProcessPoolExecutor() as ex: a=np.concatenate(list(ex.map(part_a,[(s,100) for s in range(R//100)]))); b=np.concatenate(list(ex.map(part_b,[(s,2000) for s in range(20*R//2000)])))
    se=lambda v:v.std()/len(v)**.5
    print('(a) direct covariance %.4f (%.4f), mean product of influences %.4f (%.4f)'%(a[:,0].mean(),se(a[:,0]),a[:,1].mean(),se(a[:,1]))); print('    variance of the score %.4f (%.4f), mean of the corrected estimator %.4f (%.4f), mean of the usual estimator %.4f'%(a[:,2].mean(),se(a[:,2]),(a[:,3]+a[:,1]).mean(),se(a[:,3]+a[:,1]),a[:,3].mean()))
    C=b[:,2:].mean(0).reshape(5,5); print('(b) pairwise product %.4f (%.4f); triple product %.4f (%.4f), tr(C^3) %.4f'%(b[:,0].mean(),se(b[:,0]),b[:,1].mean(),se(b[:,1]),np.trace(C@C@C)))
