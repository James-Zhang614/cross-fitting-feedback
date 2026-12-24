"""Remark 3: share of the variance that the pilot regression hides, from the formula in Appendix A, for the learner design (n=400, five folds, N=320)
and for the design with one standard normal regressor and constant variance. Writes results/pilot_formula.csv."""
import os, sys, numpy as np, pandas as pd
from scipy.optimize import brentq
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import dgp as DG
def norms(r,v):
    """|| E (a/s) rr' ||_F^2 / E (a/s)^2 for standardized regressors r, slope of the first regressor"""
    Q=(r/v[:,None]).T@r/len(r); s=r@np.linalg.solve(Q,np.eye(r.shape[1])[1])/np.sqrt(v); rt=r@np.linalg.cholesky(np.linalg.inv(r.T@r/len(r))); M=(rt*s[:,None]).T@rt/len(r); return (M**2).sum()/(s**2).mean()
rng=np.random.default_rng(5); X=DG.ar(rng,400000,5); d=dict(learners=norms(np.c_[np.ones(len(X)),X],DG.sigma2('multi',X)),one_regressor=norms(np.c_[np.ones(len(X)),X[:,0]],np.ones(len(X))))
U=(rng.chisquare(3,4000000)-3)/6**.5; th=brentq(lambda b:np.sum(U**3*np.exp(np.minimum(-b*U,3*abs(b)))),.01,8); e=np.exp(np.minimum(-th*U,3*th)); h=np.log(U*U+.01); g=(2*U/(U*U+.01)).mean()
C={'square':0.,'tilted':((2*U-th*U*U)*e).mean()/(U*U*e).mean(),'log':g,'decorrelated log':g-np.mean((h-h.mean())*U)}      # mean slope of each label
t=pd.DataFrame([dict(design=k,label=l,mean_slope=c,share_percent=100*c*c/320*v) for k,v in d.items() for l,c in C.items()]); t.to_csv('results/pilot_formula.csv',index=False,float_format='%.4g'); print(t.round(3).to_string(index=False))
