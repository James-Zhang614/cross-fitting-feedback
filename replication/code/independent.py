"""Second implementation, written separately from the main code: scikit-learn forests and xgboost, explicit hat matrix, own tilting routine.
usage: python independent.py LEARNER REPS SEED
30,000 data sets with xgb take about two hours on two cores."""
import os; os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys, numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV
import xgboost as xgb
K,n,p=5,400,5
C=np.linalg.cholesky(0.3**np.abs(np.subtract.outer(np.arange(p),np.arange(p))))
def sample(g):
    X=g.standard_normal((n,p))@C.T; s2=np.exp(-0.3+0.5*X[:,0]+0.6*(X[:,1]>0)+0.4*X[:,0]*(X[:,2]>0)); U=(g.gamma(1.5,2.0,n)-3)/np.sqrt(6); return X,s2,X.sum(1)+1+np.sqrt(s2)*U
def learn(kind,X,lab,Xnew,seed):
    if kind=='rf': m=RandomForestRegressor(100,min_samples_leaf=10,max_features=1,random_state=seed).fit(X,lab); return m.predict(Xnew)
    if kind=='xgb': m=xgb.XGBRegressor(objective='reg:gamma',n_estimators=60,max_depth=2,learning_rate=0.1,min_child_weight=10,n_jobs=1,tree_method='exact',base_score=float(lab.mean())).fit(X,lab); return m.predict(Xnew).astype(float)
    if kind=='lasso': f=lambda Z:np.hstack([Z,Z**2]); mu,sd=f(X).mean(0),f(X).std(0); m=LassoCV(cv=5,n_alphas=30,eps=0.01).fit((f(X)-mu)/sd,np.log(lab+0.01*lab.mean())); return np.exp(m.predict((f(Xnew)-mu)/sd))
def var_on(kind,Xt,yt,ft,Xnew,tilted,seed):
    H=np.column_stack([np.ones(len(Xt)),Xt]); e=yt-H@np.linalg.lstsq(H,yt,rcond=None)[0]; e2=e*e; both=np.vstack([Xnew,Xt]); k=len(Xnew)
    def cal(f,lab): f=np.maximum(f,1e-3*f[k:].mean()); return f*np.mean(lab/f[k:])
    f=np.maximum(cal(learn(kind,Xt,e2,both,seed),e2),0.05*e2.mean())
    if tilted:
        v=np.empty(len(Xt))                                   # first stage: each training fold is predicted from the other training folds
        for q in np.unique(ft): v[ft==q]=var_on(kind,Xt[ft!=q],yt[ft!=q],None,Xt[ft==q],0,seed)
        z=e/np.sqrt(v); kap=lambda b:np.exp(np.minimum(-b*z,3*abs(b))); g=lambda b:np.sum(z**3*kap(b)); b=brentq(g,-4,4) if g(-4)*g(4)<0 else 0.
        t=e2*kap(b); f=np.maximum(cal(learn(kind,Xt,t,both,seed),t),0.05*t.mean())
    return f[:k]
def hc3(X,y,w):
    H=np.column_stack([np.ones(n),X])*np.sqrt(w)[:,None]; yy=y*np.sqrt(w); G=np.linalg.inv(H.T@H); b=G@H.T@yy; hat=np.einsum('ij,jk,ik->i',H,G,H); u=(yy-H@b)/(1-hat); V=G@(H*u[:,None]**2).T@H@G; return b[1]-1,V[1,1]
def one(a):
    kind,s=a; g=np.random.default_rng([4711,s]); X,s2,y=sample(g); X2,_,y2=sample(g); fold=np.arange(n)%K; out=[]
    for des,til in (('conv',0),('one',0),('fresh',0),('conv',1)):
        w=np.empty(n)
        for k in range(K):
            te=fold==k; tr=np.isin(fold,[j for j in range(K) if j!=k] if des!='one' else [(k+1)%K,(k+2)%K]); A,B=(X2,y2) if des=='fresh' else (X,y); w[te]=1/var_on(kind,A[tr],B[tr],fold[tr],X[te],til,s*10+k)
        out.append(hc3(X,y,w))
    out.append(hc3(X,y,1/s2)); return out
if __name__=='__main__':
    kind,R,s0=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
    f='ind_%s_%d.npy'%(kind,s0); r=np.load(f) if os.path.exists(f) else np.empty((0,5,2))      # an interrupted run continues where it stopped
    with Pool(os.cpu_count()) as P:
        while len(r)<R: r=np.concatenate([r,np.array(P.map(one,[(kind,s0+i) for i in range(len(r),min(len(r)+500,R))],chunksize=10))]); np.save(f,r)
    r=r[:R]; rej=np.abs(r[:,:,0])/np.sqrt(r[:,:,1])>1.959964
    for j,nm in enumerate(['conventional square','one-way square','fresh square','conventional tilted','true weights']): print('%-6s %-20s rejection %.2f (%.2f)  variance relative to true weights %.3f  calibration %.3f'%(kind,nm,100*rej[:,j].mean(),100*rej[:,j].std()/R**.5,(r[:,j,0]**2).mean()/(r[:,4,0]**2).mean(),(r[:,j,0]**2).mean()/r[:,j,1].mean()))
    d=100*(rej[:,0].astype(float)-rej[:,1]); print('conventional minus one-way %.2f (%.2f); conventional minus fresh %.2f (%.2f); conventional minus tilted %.2f (%.2f)'%(d.mean(),d.std()/R**.5,*[f(100*(rej[:,0].astype(float)-rej[:,j])) for j in (2,3) for f in (np.mean,lambda x:np.std(x)/R**.5)]))
