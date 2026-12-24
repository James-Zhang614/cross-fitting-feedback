"""Table 1: noise eta^2 = Var h(U) and feedback zeta^2 = (E U h(U))^2 of four training labels, by numerical integration.
square: h = U^2 - 1; log: h = log(U^2 + 0.01) - mean; decorrelated log: log label minus its projection on U; tilted square: U^2 kappa_b(U) / mean - 1 with E U^3 kappa_b(U) = 0."""
import os, sys, numpy as np, csv
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq
def laws():
    """name, base law V, location and scale such that U = loc + scale V has mean 0 and variance 1"""
    out=[('Normal',stats.norm(),0.,1.),('t, 8 d.f.',stats.t(8),0.,(6/8)**.5),('t, 4 d.f.',stats.t(4),0.,(2/4)**.5)]
    out+=[('chi2, %d d.f.'%k,stats.chi2(k),-k/(2*k)**.5,1/(2*k)**.5) for k in (10,3,1)]
    for s in (.5,1.): m=np.exp(s*s/2); v=(np.exp(s*s)-1)*np.exp(s*s); out.append(('Log-normal, s=%g'%s,stats.lognorm(s),-m/v**.5,1/v**.5))
    return out
def expect(d,f):
    """E f(U); for laws on the half line substitute V = t^2, which removes the singularity of the chi-square density with one degree of freedom"""
    V,loc,sc=d; q=sorted([float(V.ppf(u)) for u in (1e-9,1e-5,1e-2,.1,.3,.5,.7,.9,.99,1-1e-5,1-1e-9)]+[-loc/sc])
    if V.support()[0]==0: g=lambda t:f(loc+sc*t*t)*V.pdf(t*t)*2*t; pts=[0.]+[x**.5 for x in q if x>0]+[np.inf]
    else: g=lambda x:f(loc+sc*x)*V.pdf(x); pts=[-np.inf]+q+[np.inf]
    return sum(quad(g,a,b,limit=400,epsabs=1e-12,epsrel=1e-10)[0] for a,b in zip(pts[:-1],pts[1:]) if b>a)
def kappa(b,u): return np.exp(np.minimum(-b*u,3*abs(b)))
def row(nm,d):
    E=lambda f:expect(d,f); heavy=nm.startswith('t, 4'); s3=0. if nm[0] in 'Nt' else E(lambda u:u**3); r=dict(law=nm,skewness=s3)
    r['sq_eta2']=np.inf if heavy else E(lambda u:u**4)-1; r['sq_zeta2']=s3**2
    l=lambda u:np.log(u*u+.01); m=E(l); z=0. if nm[0] in 'Nt' else E(lambda u:u*l(u)); v=E(lambda u:(l(u)-m)**2); r.update(log_eta2=v,log_zeta2=z*z,dec_eta2=v-z*z,dec_zeta2=0.)
    if s3==0: r.update(tilt_b=0.,tilt_eta2=r['sq_eta2'],tilt_zeta2=0.)
    else:
        b=brentq(lambda b:E(lambda u:u**3*kappa(b,u)),1e-6,6); M=E(lambda u:u*u*kappa(b,u)); r.update(tilt_b=b,tilt_eta2=E(lambda u:(u*u*kappa(b,u)/M)**2)-1,tilt_zeta2=(E(lambda u:u**3*kappa(b,u))/M)**2)
    return r
if __name__=='__main__':
    rows=[row(x[0],x[1:]) for x in laws()]; os.makedirs('results',exist_ok=True)
    with open('results/labels.csv','w',newline='') as f: w=csv.DictWriter(f,rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows: print('%-18s'%r['law'],' '.join('%s %.3f'%(k,v) for k,v in r.items() if k!='law'))
