"""Experiment 7: how much of the hidden share comes from the pilot regression. Five folds, conventional training, 32 training residuals per bin; labels from the true errors
or from pilot residuals, squares or tilted squares with the known scale and tilt. Written in numpy, independently of cfbins.c."""
import os, sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import norm
b,M=0.5021296,0.6960        # tilt of standardized chi-square errors with 3 d.f. (labels.py); M only scales the weights
def kap(u): return np.exp(np.minimum(-b*u,3*b))
LAB=['square, true errors','square, pilot residuals','tilted, true errors','tilted, pilot residuals']
def chunk(a):
    seed,n,B,dgp,R=a; g=np.random.default_rng(seed); K=5; m=n//K; fold=np.repeat(np.arange(K),m); z=g.standard_normal((R,n)); x=1+z; bi=np.minimum((norm.cdf(z)*B).astype(int),B-1)
    sg=np.sqrt(.2*(1+x*x)) if dgp==0 else np.full_like(x,.6**.5); e=sg*(g.chisquare(3,(R,n))-3)/6**.5; W=[np.empty((R,n)) for _ in LAB]; r0=np.arange(R)[:,None]*B
    for k in range(K):
        tr=fold!=k; te=~tr; xt=x[:,tr]; et=e[:,tr]; xb=xt.mean(1,keepdims=True); s=((xt-xb)*et).sum(1,keepdims=True)/((xt-xb)**2).sum(1,keepdims=True); r=et-et.mean(1,keepdims=True)-s*(xt-xb); fl=(r0+bi[:,tr]).ravel(); c=np.maximum(np.bincount(fl,minlength=R*B),1)
        for w,t in zip(W,(et**2,r**2,et**2*kap(et/sg[:,tr])/M,r**2*kap(r/sg[:,tr])/M)): w[:,te]=1/np.maximum(np.bincount(fl,t.ravel(),R*B)/c,.05)[r0+bi[:,te]]
    o=[]
    for w in W: S=((x-(w*x).mean()/w.mean())*w*e).reshape(R,K,m).sum(2); o+=[(S.sum(1)**2-(S**2).sum(1)).mean(),(S**2).sum(1).mean()]
    return o
if __name__=='__main__':
    rows=[]
    for n,B,dgp,R in ((400,10,0,400000),(400,10,1,400000),(800,20,0,200000),(1600,40,0,100000)):
        c=400000//n; seeds=np.random.SeedSequence([707,n,dgp]).generate_state(R//c)
        with ProcessPoolExecutor() as ex: v=np.array(list(ex.map(chunk,[(int(s),n,B,dgp,c) for s in seeds])))
        m,g=v[:,0::2],v[:,1::2]; r=m.mean(0)/g.mean(0); J=(m-r*g)/g.mean(0); se=J.std(0,ddof=1)/len(v)**.5
        for i,l in enumerate(LAB): rows.append(dict(n=n,cells=B,variance='0.2(1+x^2)' if dgp==0 else 'constant',label=l,hidden_share=100*r[i],se=100*se[i],minus_true_errors=100*(r[i]-r[i-1]) if i%2 else np.nan,minus_true_errors_se=100*(J[:,i]-J[:,i-1]).std(ddof=1)/len(v)**.5 if i%2 else np.nan))
        print(n,dgp,' | '.join('%s %.2f (%.2f)'%(l,100*r[i],100*se[i]) for i,l in enumerate(LAB)),flush=True)
    os.makedirs('results',exist_ok=True); pd.DataFrame(rows).to_csv('results/pilot_channel.csv',index=False,float_format='%.4g')
