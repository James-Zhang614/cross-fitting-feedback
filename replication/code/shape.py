"""Does the shape of the standardized errors change with the covariates in the eight real regressions? Skewness and tilt exponent of the standardized residuals
within thirds of the fitted variance. Reads out/real_*.npz (written by realdata.py), writes results/real_shape.csv."""
import numpy as np, pandas as pd
from scipy.optimize import brentq
def theta(z):
    g=lambda b:np.sum(z**3*np.exp(np.minimum(-b*z,3*abs(b)))); return brentq(g,-8,8) if g(-8)*g(8)<0 else np.nan
def skew(z): e=z-z.mean(); return (e**3).mean()/(e**2).mean()**1.5
if __name__=='__main__':
    rows=[]
    for nm in pd.read_csv('results/real_data_sets.csv').data:
        d=np.load('out/real_%s.npz'%nm); v,z,y=d['v'],d['z'],d['y']; a,b=np.quantile(v,[1/3,2/3]); G=[v<=a,(v>a)&(v<=b),v>b]
        rows.append(dict(data=nm,skewness=skew(z),theta=theta(z),share_at_minimum=(y==y.min()).mean(),**{'skewness_%s'%t:skew(z[g]) for t,g in zip(('low','middle','high'),G)},**{'theta_%s'%t:theta(z[g]/np.sqrt((z[g]**2).mean())) for t,g in zip(('low','middle','high'),G)}))
    d=pd.DataFrame(rows); d.to_csv('results/real_shape.csv',index=False,float_format='%.4g'); print(d.round(2).to_string(index=False))
