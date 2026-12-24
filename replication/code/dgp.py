"""Data generating processes shared by the learner experiments."""
import os, numpy as np
_real={}
def real(name):
    """features X, regressors R (standardized, regressor of interest first), fitted variances v and the pool z of standardized residuals of a real regression"""
    if name not in _real: _real[name]=dict(np.load(os.path.join('out','real_%s.npz'%name)))
    return _real[name]
def errors(rng,law,size):
    """standardized errors: mean 0, variance 1"""
    if law=='normal': return rng.standard_normal(size)
    if law=='chi2': return (rng.chisquare(3,size)-3)/6**.5
    if law=='signs': return np.abs((rng.chisquare(3,size)-3)/6**.5)*rng.choice([-1.,1.],size)
    if law=='lognormal': return (np.exp(rng.standard_normal(size))-np.exp(.5))/np.sqrt((np.e-1)*np.e)
    if law=='t4': return rng.standard_t(4,size)/2**.5
    if law=='lnsigns': return np.abs((np.exp(rng.standard_normal(size))-np.exp(.5))/np.sqrt((np.e-1)*np.e))*rng.choice([-1.,1.],size)
    if law=='pareto': a=4.5; return (rng.random(size)**(-1/a)-a/(a-1))/np.sqrt(a/((a-1)**2*(a-2)))
    raise ValueError(law)
def ar(rng,n,p,r=0.3):
    Z=rng.standard_normal((n,p)); X=Z.copy()
    for j in range(1,p): X[:,j]=r*X[:,j-1]+(1-r*r)**.5*Z[:,j]
    return X
def sigma2(dgp,X):
    if dgp=='pilot': return 0.2*(1+X[:,0]**2)
    return np.exp(-0.3+0.5*X[:,0]+0.6*(X[:,1]>0)+0.4*X[:,0]*(X[:,2]>0))      # 'multi': nonlinear with an interaction, sd of log variance about 0.8
def draw(rng,dgp,n,p,law):
    """returns features X (n x p), regressors R (first column is the regressor of interest, no constant), sigma2, y with all slopes equal to one"""
    if dgp.startswith('real:'):   # covariates and variances of a real data set, errors drawn from its standardized residuals
        d=real(dgp[5:]); i=rng.permutation(len(d['v'])); X,R,v=d['X'][i],d['R'][i],d['v'][i]; return X,R,v,1+R.sum(1)+np.sqrt(v)*rng.choice(d['z'],len(v))
    X=1+rng.standard_normal((n,1)) if dgp=='pilot' else ar(rng,n,p)
    R=X if dgp=='pilot' else X[:,:min(p,5)]; v=sigma2(dgp,X); y=1+R.sum(1)+np.sqrt(v)*errors(rng,law,n); return X,R,v,y
