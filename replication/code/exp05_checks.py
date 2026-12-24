"""Experiment 5: number of folds, averaging over random splits, skewness that depends on the covariate, and bootstrap tests that refit the weights (binned weights)."""
import sys, time, pickle, os, ctypes, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import cfbins; from cfbins import *; from reduce import *
def folds(out,R=1000000):
    for K in (2,4,5,8,10,20):
        D=[('conv S',conventional(K),0,0),('fresh S',conventional(K),0,3),('conv T',conventional(K),4,0),('fresh T',conventional(K),4,3),('true',cycle(K),0,2)]
        if K%2: D.insert(1,('oneway S',oneway(K),0,0))
        c=run(R,800,K,20,D,law='chi2',seed=505,reduce=reduce_chunk,chunk=1000); r=Res(c,[d[0] for d in D]); out['K',K]=(r.a.astype('f4'),r.names); print('K',K,' '.join('%s %.2f/%.2f rho %.4f var %.3f'%(d,100*r.mean(d,'rej_hc3'),100*r.mean(d,'rej_loo'),r.rho_lin(d)[0],r.mean(d,'err2')/r.mean('true','err2')) for d in r.names),flush=True)
def varying(out,R=1000000):
    K=5; D=[('conv S',conventional(K),0,0),('oneway S',oneway(K),0,0),('fresh S',conventional(K),0,3),('conv T',conventional(K),4,0),('conv T local',conventional(K),5,0),('conv L',conventional(K),1,0),('true',cycle(K),0,2)]
    for n in (400,1600):
        c=run(R*400//n,n,K,n//40,D,law='flip',seed=506,reduce=reduce_chunk,chunk=1000 if n==400 else 250); r=Res(c,[d[0] for d in D]); out['flip',n]=(r.a.astype('f4'),r.names); print('flip',n,' '.join('%s %.2f/%.2f rho %.4f var %.3f'%(d,100*r.mean(d,'rej_hc3'),100*r.mean(d,'rej_loo'),r.rho_lin(d)[0],r.mean(d,'err2')/r.mean('true','err2')) for d in r.names),flush=True)
def _rep(a):
    R,seed,n,K,B,law,par,Ts,lab,S=a; L=ctypes.CDLL(cfbins.LIB); d=ctypes.c_double; i=ctypes.c_int; L.simrepeat.argtypes=[ctypes.c_int64,ctypes.c_uint64,i,i,i,i,i,d,d,i,ctypes.c_void_p,ctypes.c_void_p,i,ctypes.c_void_p]; o=np.empty((R,len(lab),3)); T=np.ascontiguousarray(Ts,np.int32); l=np.asarray(lab,np.int32)
    L.simrepeat(R,seed,n,K,B,0,law,par,0.05,len(lab),T.ctypes.data,l.ctypes.data,S,o.ctypes.data); r=np.abs(o[:,:,0]); return np.stack([(r>Z*np.sqrt(o[:,:,1])).mean(0),(r>Z*np.sqrt(o[:,:,2])).mean(0),(o[:,:,0]**2).mean(0),o[:,:,1].mean(0)],1)
def repeated(out,R=200000):
    K=5; nm=['conv S','oneway S','conv T']; Ts=np.stack([conventional(K),oneway(K),conventional(K)]); build()
    for S in (1,2,5,20):
        r=R if S<20 else R//2; seeds=np.random.SeedSequence([507,S]).generate_state(r//1000,np.uint64)
        with ProcessPoolExecutor() as ex: a=np.stack(list(ex.map(_rep,[(1000,int(s),800,K,20,1,3.,Ts,[0,0,4],S) for s in seeds])))
        out['splits',S]=(a.astype('f4'),nm); print('splits',S,' '.join('%s %.2f (%.2f) / %.2f sd %.5f'%(q,100*a[:,j,0].mean(),100*a[:,j,0].std()/len(a)**.5,100*a[:,j,1].mean(),a[:,j,2].mean()**.5) for j,q in enumerate(nm)),flush=True)
def _boot(a):
    R,seed,n,K,B,law,par,Ts,lab,nb=a; L=ctypes.CDLL(cfbins.LIB); d=ctypes.c_double; i=ctypes.c_int; L.simboot.argtypes=[ctypes.c_int64,ctypes.c_uint64,i,i,i,i,i,d,d,i,ctypes.c_void_p,ctypes.c_void_p,i,ctypes.c_void_p]; o=np.empty((R,len(lab),5)); T=np.ascontiguousarray(Ts,np.int32); l=np.asarray(lab,np.int32)
    L.simboot(R,seed,n,K,B,0,law,par,0.05,len(lab),T.ctypes.data,l.ctypes.data,nb,o.ctypes.data); return np.concatenate([(np.abs(o[:,:,1])>Z)[:,:,None],o[:,:,2:]<=0.05+1e-9],2).mean(0)
def bootstrap(out,R=100000):
    K=5; nm=['conv S','oneway S']; Ts=np.stack([conventional(K),oneway(K)]); build()
    for n in (400,1600):
        r=R*400//n; seeds=np.random.SeedSequence([508,n]).generate_state(r//100,np.uint64)
        with ProcessPoolExecutor() as ex: a=np.stack(list(ex.map(_boot,[(100,int(s),n,K,n//40,1,3.,Ts,[0,0],199) for s in seeds])))
        out['boot',n]=(a.astype('f4'),nm); print('boot',n,' '.join('%s HC3 %.2f signs %.2f Mammen %.2f pairs %.2f (%.2f)'%(q,*(100*a[:,j].mean(0)),100*a[:,j,0].std()/len(a)**.5) for j,q in enumerate(nm)),flush=True)
def _corr(o):
    v=o[:,0,1]; t=np.abs(o[:,0,0]); l=o[:,0,2]/v; f=o[:,0,3]/v; r=lambda c:(t>Z*np.sqrt(v*(1+np.maximum(c,0)))).mean(); return np.array([r(0*l),r(l),r(f),l.mean(),(l*l).mean(),f.mean(),(f*f).mean()])
def corrections(out,R=1000000):
    """the correction from single observations against the correction from whole folds"""
    for K,n in ((5,400),(10,400),(5,1600),(10,1600)):
        a=np.stack(run(R*400//n,n,K,n//40,[('conv S',conventional(K),0,0)],law='chi2',seed=509,fold=True,centre=False,reduce=_corr,chunk=1000 if n==400 else 250)); out['corr',(K,n)]=(a.astype('f4'),['conv S']); m=a.mean(0)
        print('corrections K %d n %d: HC3 %.2f single %.2f folds %.2f (%.2f) | share single %.3f sd %.3f folds %.3f sd %.3f'%(K,n,*(100*m[:3]),100*a[:,0].std()/len(a)**.5,m[3],(m[4]-m[3]**2)**.5,m[5],(m[6]-m[5]**2)**.5),flush=True)
if __name__=='__main__':
    out={}; folds(out); varying(out); repeated(out); bootstrap(out); corrections(out); pickle.dump(out,open('out/E5_checks.pkl','wb'))
