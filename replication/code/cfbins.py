
"""Python driver for cfbins.c: training designs, parallel runs and summaries."""
import ctypes, os, subprocess, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE=os.path.dirname(os.path.abspath(__file__)); LIB=os.path.join(HERE,'libcfbins.so'); NQ=20
def build():
    c=os.path.join(HERE,'cfbins.c')
    if not os.path.exists(LIB) or os.path.getmtime(LIB)<os.path.getmtime(c):
        subprocess.run(['gcc','-O3','-march=native','-ffast-math','-shared','-fPIC','-o',LIB,c,'-lm'],check=True)
def _lib():
    L=ctypes.CDLL(LIB); d=ctypes.c_double; i=ctypes.c_int
    L.simbins.argtypes=[ctypes.c_int64,ctypes.c_uint64,i,i,i,i,i,d,d,i,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,i,ctypes.c_void_p]; return L
# ---- training designs: T[k,j]=1 when fold k uses weights trained on fold j ----
def shift(K,js):
    T=np.zeros((K,K),int)
    for k in range(K):
        for j in js: T[k,(k+j)%K]=1
    return T
def reciprocal4(): return np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]])
def cycle(K): return shift(K,[1])
def conventional(K): return np.ones((K,K),int)-np.eye(K,dtype=int)
def oneway(K): return shift(K,range(1,(K-1)//2+1))           # rotational tournament
def ring(K): return shift(K,[1,K-1]) if K>2 else shift(K,[1])  # two adjacent neighbours
def sequential(K): return np.tril(np.ones((K,K),int),-1)
def own(K): return np.ones((K,K),int)
def mutual_pairs(T): return int((T*T.T).sum()-(np.diag(T)).sum())//2
LAW=dict(normal=(0,0.),chi2=(1,3.),signs=(2,3.),lognormal=(3,1.),t=(4,5.),pareto=(5,5.),negchi2=(6,3.),flip=(7,3.))
def _job(a):
    R,seed,n,K,B,dgp,law,par,fl,Ts,labels,kinds,fold,mu,Ds=a; L=_lib(); nd=len(labels); out=np.empty((R,nd,NQ))
    Ts=np.ascontiguousarray(Ts,np.int32); la=np.asarray(labels,np.int32); ki=np.asarray(kinds,np.int32)
    mu=None if mu is None else np.asarray(mu,float); Ds=None if Ds is None else np.asarray(Ds,float)
    L.simbins(R,seed,n,K,B,dgp,law,par,fl,nd,Ts.ctypes.data,la.ctypes.data,ki.ctypes.data,None if mu is None else mu.ctypes.data,None if Ds is None else Ds.ctypes.data,int(fold),out.ctypes.data); return out
def run(R,n,K,B,designs,law='chi2',par=None,dgp=0,floor=0.05,seed=20261223,chunk=2000,workers=None,fold=False,reduce=None,centre=True,cR=100000):
    """designs: list of (name, T, label, kind); kind 0 learned weights, 1 OLS, 2 true weights, 3 weights trained on an independent copy of the data. reduce(out)->array is averaged by chunk."""
    build(); lid,p0=LAW[law]; par=p0 if par is None else par
    Ts=np.stack([d[1] for d in designs]); lab=[d[2] for d in designs]; kin=[d[3] for d in designs]
    nc=int(np.ceil(R/chunk)); ss=np.random.SeedSequence([seed,n,K,B,lid,int(par*1000),dgp]).generate_state(nc,np.uint64)
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex:
        mu=Ds=None
        if centre:   # population centre and denominator of each design, from a separate preliminary run
            cc=max(4,min(nc,cR//chunk)); s0=np.random.SeedSequence([seed+1,n,K,B,lid,int(par*1000),dgp]).generate_state(cc,np.uint64)
            c=np.mean(list(ex.map(_Red(_centre),[(chunk,int(q),n,K,B,dgp,lid,par,floor,Ts,lab,kin,False,None,None) for q in s0])),0); mu,Ds=c[0],c[1]
        jobs=[(chunk,int(s),n,K,B,dgp,lid,par,floor,Ts,lab,kin,fold,mu,Ds) for s in ss]
        res=list(ex.map(_job if reduce is None else _Red(reduce),jobs))
    return np.concatenate(res) if reduce is None else res
def _centre(o): return np.stack([o[:,:,3].mean(0),o[:,:,19].mean(0)])   # out[3] holds the weighted mean of x when no fold correction is asked for
class _Red:
    def __init__(s,f): s.f=f
    def __call__(s,a): return s.f(_job(a))
