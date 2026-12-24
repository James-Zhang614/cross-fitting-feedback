
"""Chunk-level reducer for cfbins output and summary tables with paired Monte Carlo errors."""
import numpy as np
Z=1.959963984540054
FOLD=0.0   # set to 1 when the engine was asked for the leave-two-folds-out correction
NAMES=['rej_hc3','rej_loo','rej_fold','rej_max','err','err2','v_hc3','v_loo','v_fold','len_hc3','Sk2','Smut','Soth','S3','ss_marg','ss_mut','ss_oth','S','v0true','loo_true','len_fold','rej_foldp','lin_marg','lin_mut','lin_oth','t_mean','t_var','v_fix']
def reduce_fold(o):
    global FOLD; FOLD=1.0; a=reduce_chunk(o); FOLD=0.0; return a
def reduce_chunk(o):
    """o: R x nd x NQ -> nd x len(NAMES) of chunk means."""
    b=o[:,:,0]; v3=o[:,:,1]; vl=v3+o[:,:,2]; fold=o[:,:,3]*FOLD; vf=v3+fold; lo=0.25*v3
    vl=np.maximum(vl,lo); vfb=np.maximum(vf,lo); vfp=v3+np.maximum(fold,0)
    f=lambda v: (np.abs(b)>Z*np.sqrt(v)).mean(0)
    cols=[f(v3),f(vl),f(vfb),f(v3+np.maximum(o[:,:,2],0)),b.mean(0),(b*b).mean(0),v3.mean(0),o[:,:,2].mean(0),fold.mean(0),2*Z*np.sqrt(v3).mean(0),
          o[:,:,5].mean(0),o[:,:,6].mean(0),o[:,:,7].mean(0),o[:,:,8].mean(0),o[:,:,11].mean(0),o[:,:,12].mean(0),o[:,:,13].mean(0),o[:,:,9].mean(0),o[:,:,14].mean(0),o[:,:,15].mean(0),2*Z*np.sqrt(vfb).mean(0),f(vfp),o[:,:,16].mean(0),o[:,:,17].mean(0),o[:,:,18].mean(0),(b/np.sqrt(v3)).mean(0),(b*b/v3).mean(0),f(np.broadcast_to(v3.mean(0),v3.shape))]
    return np.stack(cols,1)
class Res:
    def __init__(s,chunks,names): s.a=np.stack(chunks); s.names=list(names)
    def col(s,d,q): return s.a[:,s.names.index(d),NAMES.index(q)]
    def mean(s,d,q): return s.col(d,q).mean()
    def se(s,d,q): c=s.col(d,q); return c.std(ddof=1)/np.sqrt(len(c))
    def diff(s,d1,d2,q,q2=None): c=s.col(d1,q)-s.col(d2,q2 or q); return c.mean(), c.std(ddof=1)/np.sqrt(len(c))
    def rho_lin(s,d):
        a,b=s.col(d,'lin_mut'),s.col(d,'lin_marg'); r=a.mean()/b.mean(); return r,(a-r*b).std(ddof=1)/np.sqrt(len(a))/b.mean()
    def calib(s,d):
        a,b=s.col(d,'err2'),s.col(d,'v_hc3'); r=a.mean()/b.mean(); return r,(a-r*b).std(ddof=1)/np.sqrt(len(a))/b.mean()
    def rho(s,d,score=False):
        """mutual share of the marginal variance, slope score unless score=True, with a delta-method s.e."""
        a,b=(s.col(d,'Smut'),s.col(d,'Sk2')) if score else (s.col(d,'ss_mut'),s.col(d,'ss_marg')); r=a.mean()/b.mean(); return r,(a-r*b).std(ddof=1)/np.sqrt(len(a))/b.mean()
