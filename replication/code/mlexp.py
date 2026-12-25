"""Learned variance weights under five-fold training designs.
usage: python mlexp.py DGP LAW N P REPS LEARNER[,LEARNER...] [full|key|share|decomp|corr|recip] [options] [tag] [first replication]
key: conventional, one-way and fresh-data training with the learner's natural label, conventional training with the decorrelated label; the correction from whole folds needs no extra fits
share: key, with the whole-fold correction for the decorrelated label as well; full: share, with own-sample training and the ring
decomp: share, with fresh-data training for the decorrelated label as well
corr: conventional training with corrections from whole folds, blocks and single observations; recip: natural label and blocks only.
Each replication draws one data set (seeded by its index, so that learners and designs are paired) and evaluates all designs on it."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import sys, time, pickle, zlib, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import learners as LR, dgp as DG
K=5; BL=4; Z=1.959963984540054; FLOOR=0.05      # folds, blocks per fold for the block-level correction, critical value, floor as a share of the average label
NATURAL=dict(tree='S',rf='S',xgb='S',nn='S',sb='S',krr='L',lasso='L',enet='L')
Q=['err','v_hc3','corr','marg','mut_loo','mut_raw','tot2','v_true','neff','corr_one','mut_one','corr_block','mut_block','instability','sq_block']   # corrections from whole folds, single observations, blocks; mut_*: the same with true errors; sq_block: sum of the squared block influences
class Data:
    """original sample in rows 0..n-1 and, for the fresh-data benchmark, an independent copy in rows n..2n-1"""
    def __init__(s,rng,dgp,n,p,law):
        a=DG.draw(rng,dgp,n,p,law); b=DG.draw(rng,dgp,n,p,law); s.n=n; s.X=np.vstack([a[0],b[0]]); s.v=a[2]; R=np.vstack([a[1],b[1]]); s.H=np.c_[np.ones(2*n),R]; s.y=np.r_[a[3],b[3]]
        s.eps=a[3]-1-a[1].sum(1); s.block=np.arange(n)*(K*BL)//n; s.fold=s.block//BL; s.te=np.arange(n); s._K=s._B=s._Q=None
    @property
    def gram(s):
        if s._K is None: s._K=LR.gram(s.X)
        return s._K
    @property
    def basis(s):
        if s._B is None: s._B=LR.spline_basis(s.X[:,:10])
        return s._B
    @property
    def quad(s):
        if s._Q is None: s._Q=np.hstack([s.X,s.X**2])
        return s._Q
def tilt(z):
    """exponent of the tilted label exp(min(-b z, 3|b|)), where b makes the label z^2 exp(.) uncorrelated with z"""
    b=0.
    for _ in range(40):
        u=-b*z; cap=3*abs(b); cut=u>cap; t=z**3*np.exp(np.minimum(u,cap)); d=np.clip(t.sum()/(t*np.where(cut,3*np.sign(z),z)).sum(),-.5,.5); b=float(np.clip(b+d,-4,4))
        if abs(d)<1e-6: break
    return np.minimum(-b*z,3*abs(b))
def fit(name,lab,t,D,tr,xi2,seed,te):
    sq=lab in 'ST'; f=None
    if name=='tree': f=LR.forest(D.X,t,tr,ntree=1,mtry=D.X.shape[1],minleaf=10,maxdepth=3,boot=0,te=te)
    elif name=='rf': f=LR.forest(D.X,t,tr,ntree=100,minleaf=OPT.get('leaf',10),seed=seed,te=te)
    elif name=='xgb': f=LR.xgbfit(D.X,t,tr,'reg:gamma' if sq else 'reg:squarederror',rounds=OPT.get('rounds',60),te=te)
    elif name=='nn': f=LR.net(D.X,t,tr,0 if sq else 1,epochs=OPT.get('epochs',120),seed=seed,te=te)
    elif name=='krr': f=LR.krr(D.X,t,tr,K=D.gram,te=te,lams=(1e-2,3e-2,1e-1,3e-1))
    elif name in('lasso','enet'): f=LR.enet(D.quad,t,tr,1. if name=='lasso' else .5,seed=seed,te=te)
    elif name=='sb': return LR.sandwich(D.basis,xi2,t,tr,seed=seed,te=te)
    return f if sq else np.exp(f)
def fit_loo(name,lab,t,D,tr,seed,te):
    """predictions at te and, column by column, the predictions at the n sample points without training observation j:
    out-of-bag trees for the forest, the closed form at a fixed penalty for kernel ridge regression; no extra fits"""
    n=D.n
    if name=='rf':
        f,tp,ib=LR.forest(D.X,t,tr,ntree=100,minleaf=OPT.get('leaf',10),seed=seed,te=te,trees=True); o=(ib==0).astype(float); c=o.sum(0); F=tp[:,:n].T@(o/np.maximum(c,1)); F[:,c==0]=f[:n,None]
    else: f,(_,_,al,d,inv)=LR.krr(D.X,t,tr,K=D.gram,te=te,lams=(1e-2,3e-2,1e-1,3e-1),full=True); F=f[:n,None]-(D.gram[np.ix_(te[:n],tr)]@inv)*(al/d)
    return (f,F) if lab in 'ST' else (np.exp(f),np.exp(F))
OPT={}
def pilot(D,tr):
    H=D.H[tr]; G=np.linalg.inv(H.T@H); e=D.y[tr]-H@(G@(H.T@D.y[tr])); H0=np.delete(H,1,1); x=H[:,1]; xi=x-H0@np.linalg.lstsq(H0,x,rcond=None)[0]; return e,xi*xi
def variance(name,lab,D,tr,seed,first=None,loo=None,off=0):
    """variance estimate trained on the rows tr of copy off (0: the sample, 1: the independent copy), at the n sample points followed by the n rows of that copy.
    Its scale is that of the label: the average ratio of label to estimate is one (average difference zero for log labels). The constant that relates the label to the variance
    is the same for every training set, so weights from different folds can be combined. Labels: S square, L log, T tilted square, D decorrelated log; T and D need
    first-stage variances of the training rows (argument first), predicted by models that do not contain the row."""
    n=D.n; own=n+tr-off*n; te=np.r_[D.te,off*n+np.arange(n)]; e,xi2=pilot(D,tr); m=np.mean(e*e); le=np.log(e*e+0.01*m)
    def finish(lb,t,s,F=None):
        low=1e-3*np.mean(s[own]) if np.mean(s[own])>0 else 1e-12; s=np.maximum(s,low)
        if lb in 'ST': c=np.mean(t/s[own]); fl=FLOOR*t.mean()
        else: c=np.exp(np.mean(t-np.log(s[own]))); fl=FLOOR*np.exp(t.mean())
        if F is not None: loo['s']=np.maximum(np.maximum(F,low)*c,fl)
        return np.maximum(s*c,fl)
    def base(lb):
        t=e*e if lb=='S' else le
        if loo is not None: return finish(lb,t,*fit_loo(name,lb,t,D,tr,seed,te))
        return finish(lb,t,fit(name,lb,t,D,tr,xi2,seed,te))
    if lab in 'SL': return base(lab)
    v=first if first is not None else base('S' if lab=='T' else 'L')[own]; z=e/np.sqrt(v)
    if lab=='T': t=e*e*np.exp(tilt(z))
    else: r=le-np.log(v); r=r-r.mean(); t=le-(r@z)/(z@z)*z
    return finish(lab,t,fit(name,lab,t,D,tr,xi2,seed,te))
def wls(D,w):
    n=D.n; H=D.H[:n]; A=H*w[:,None]; M=np.linalg.inv(H.T@A); b=M@(A.T@D.y[:n]); u=D.y[:n]-H@b; l=H@M[:,1]; lev=((H@M)*H).sum(1)*w; c=l*u/(1-lev); return b[1]-1,((c*w)**2).sum(),c
SETS=dict(conv=lambda k:[j for j in range(K) if j!=k],ring=lambda k:[(k+1)%K,(k+K-1)%K],oneway=lambda k:[(k+1)%K,(k+2)%K],own=lambda k:list(range(K)))
def replicate(a):
    dgp,law,n,p,names,mode,rep,opt=a; OPT.clear(); OPT.update(opt)
    rng=np.random.default_rng(np.random.SeedSequence([20261223,zlib.crc32(('%s-%s'%(dgp,law)).encode()),n,p,rep])); D=Data(rng,dgp,n,p,law); out={}
    w0=1/D.v; H=D.H[:n]; M0=np.linalg.inv(H.T@(H*w0[:,None])); ce=(H@M0[:,1])*D.eps; vt=M0[1,1]; info=(H@M0[:,1])**2*w0; info=info/info.sum()
    def record(w,mutual=None,down=None,one=None,minus=None,other=None):
        nu=sq=np.nan
        if other is not None: d=np.log(w/other); nu=.5*(info@(d-info@d)**2)      # half the variance of the log ratio to weights from an independent copy of the training data
        b,V,c=wls(D,w); g=ce*w; S=np.bincount(D.fold,g,K); mr=0. if mutual is None else sum(S[k]*S[l] for k in range(K) for l in range(K) if k!=l and mutual(k,l)); G=Gt=Go=Got=Gb=Gbt=np.nan
        if minus is not None: d=w[:,None]-minus; M=BM@(c[:,None]*d); Gb=(M*M.T).sum(); M=BM@(ce[:,None]*d); Gbt=(M*M.T).sum(); sq=(M*M).sum()
        if one is not None: M=c[:,None]*one; Go=(M*M.T).sum(); M=ce[:,None]*one; Got=(M*M.T).sum()
        if down is not None:
            dr=np.zeros((K,K)); dt=np.zeros((K,K))
            for k in range(K):
                ii=D.fold==k
                for l in range(K):
                    if l!=k: d=w[ii]-down[k,l][ii]; dr[k,l]=c[ii]@d; dt[k,l]=ce[ii]@d
            G=(dr*dr.T).sum(); Gt=(dt*dt.T).sum()
        return [b,V,G,(g*g).sum(),Gt,mr,S.sum()**2,vt,w.sum()**2/(w*w).sum(),Go,Got,Gb,Gbt,nu,sq]
    BM=(np.arange(K*BL)[:,None]==D.block[None]).astype(float)      # block membership
    out['ols']=record(np.ones(n)); out['true']=record(w0); seedb=rep*1000
    allm=lambda k,l:True; ringm=lambda k,l:(k-l)%K in(1,K-1)
    for nm in names:
        N=NATURAL[nm]; dec='T' if N=='S' else 'D'; ch={}; lo={}
        def est(folds,lab,off=0,drop=None):
            """variance function trained on the given folds, without block drop, of the sample (off=0) or of its independent copy (off=1)"""
            if drop is not None and drop//BL not in folds: drop=None
            key=(tuple(sorted(folds)),lab,off,drop)
            if key not in ch:
                tr=np.flatnonzero(np.isin(D.fold,folds)&(D.block!=(-1 if drop is None else drop))); v=None
                if lab in 'TD' and not OPT.get('insample'):       # first stage: every training fold is predicted by a model for the other training folds
                    v=np.empty(n)
                    for f in folds: q=D.fold==f; v[q]=est([j for j in folds if j!=f],'S' if lab=='T' else 'L',off,drop)[n:][q]
                    v=v[tr]
                l={} if mode=='corr' and nm in('rf','krr') and lab==N and drop is None and len(folds)==K-1 else None
                ch[key]=variance(nm,lab,D,tr+off*n,seedb+sum(1<<j for j in folds),v,l,off)
                if l: lo[key[0]]=(tr,l['s'])
            return ch[key]
        def assemble(des,lab,off=0):
            w=np.empty(n)
            for k in range(K): ii=D.fold==k; w[ii]=1/est(SETS[des](k),lab,off)[:n][ii]
            return w
        def single(w):
            if not lo: return None
            M=np.zeros((n,n))
            for k in range(K): ii=np.flatnonzero(D.fold==k); tr,sl=lo[tuple(SETS['conv'](k))]; M[np.ix_(ii,tr)]=w[ii][:,None]-1/sl[ii]
            return M
        def down(lab):
            o={}
            for k in range(K):
                for l in range(K):
                    if k!=l: o[k,l]=1/est([j for j in range(K) if j not in(k,l)],lab)[:n]
            return o
        def minus(w,lab):
            """weights of every observation when one block is left out of its training folds"""
            W=np.repeat(w[:,None],K*BL,1)
            for k in range(K):
                ii=np.flatnonzero(D.fold==k)
                for b in range(K*BL):
                    if b//BL!=k: W[ii,b]=1/est(SETS['conv'](k),lab,0,b)[:n][ii]
            return W
        r={}; w=assemble('conv',N); wd=None if mode=='recip' else assemble('conv',dec)
        if mode=='corr': r['conv '+N]=record(w,allm,down(N),single(w),minus(w,N)); r['conv '+dec]=record(wd,allm,down(dec),None,minus(wd,dec))
        elif mode=='recip': r['conv '+N]=record(w,allm,None,None,minus(w,N))
        else:
            wf=assemble('conv',N,1); r['conv '+N]=record(w,allm,down(N),other=wf); r['oneway '+N]=record(assemble('oneway',N)); r['fresh '+N]=record(wf); r['conv '+dec]=record(wd,allm,down(dec) if mode!='key' else None)
            if mode=='decomp': r['fresh '+dec]=record(assemble('conv',dec,1))      # fresh-data training with the decorrelated label (Section 6.10)
        if mode=='full': r['own '+N]=record(assemble('own',N)); r['ring '+N]=record(assemble('ring',N),ringm)
        for k_,v_ in r.items(): out[nm+' '+k_]=v_
    return out
def chunk(a): return [replicate(a[:6]+(r,a[7])) for r in a[6]]
def run(dgp,law,n,p,R,names,mode='full',opt={},workers=None,start=0,tag=''):
    LR.build(); t=time.time(); step=20; jobs=[(dgp,law,n,p,names,mode,range(i,min(i+step,start+R)),opt) for i in range(start,start+R,step)]
    with ProcessPoolExecutor(workers or os.cpu_count()) as ex: res=[x for c in ex.map(chunk,jobs) for x in c]
    des=list(res[0]); A=np.array([[x[d] for d in des] for x in res],np.float32); f='out/ml_%s_%s_%d_%d_%s%s.npz'%(dgp,law,n,p,'-'.join(names),tag); np.savez_compressed(f,A=A,des=des,Q=Q); print(f,A.shape,'%.0fs'%(time.time()-t),flush=True); summary(A,des); return A,des
def summary(A,des):
    for i,d in enumerate(des):
        a=A[:,i].astype(float); s=np.sqrt(a[:,1]); t=np.abs(a[:,0]); f=lambda c:'%.2f'%(100*(t>Z*np.sqrt(a[:,1]+np.maximum(a[:,c],0))).mean()) if np.isfinite(a[:,c]).all() else '-'; g=lambda c:'%.2f'%(100*a[:,c].mean()/a[:,3].mean()) if np.isfinite(a[:,c]).all() else '-'
        print('  %-18s rejection %.2f corrected: folds %s blocks %s single %s | variance/true %.3f, /HC3 %.3f | hidden share %%: folds %s blocks %s single %s direct %.2f | length %.4f'%(d,100*(t>Z*s).mean(),f(2),f(11),f(9),(a[:,0]**2).mean()/a[:,7].mean(),(a[:,0]**2).mean()/a[:,1].mean(),g(4),g(12),g(10),100*a[:,5].mean()/a[:,3].mean(),2*Z*s.mean()),flush=True)
if __name__=='__main__':
    dgp,law,n,p,R,names=sys.argv[1:7]; mode=sys.argv[7] if len(sys.argv)>7 else 'full'; opt=eval(sys.argv[8]) if len(sys.argv)>8 else {}; tag=sys.argv[9] if len(sys.argv)>9 else ''
    for nm in names.split(','): run(dgp,law,int(n),int(p),int(R),[nm],mode,opt,tag=tag,start=int(sys.argv[10]) if len(sys.argv)>10 else 0)
