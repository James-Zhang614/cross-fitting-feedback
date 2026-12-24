"""Quick checks: learners against scikit-learn, and the main facts about binned variances. The identities of Theorems 1 and 2 with complete refits are in check_identities.py."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[v]='1'
import sys, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import learners as LR, cfbins; from cfbins import *; from reduce import *
def check(name,ok,info=''): print(('ok    ' if ok else 'FAIL  ')+name,info,flush=True); assert ok,name
def learners():
    from sklearn.tree import DecisionTreeRegressor; from sklearn.ensemble import RandomForestRegressor; from sklearn.linear_model import Lasso, ElasticNet; from sklearn.kernel_ridge import KernelRidge
    LR.build(); g=np.random.default_rng(3); n,p=400,5; X=g.standard_normal((n,p)); f=np.sin(2*X[:,0])+X[:,1]*(X[:,2]>0); y=f+g.standard_normal(n)*.5; tr=np.arange(320); te=np.arange(320,400)
    a=DecisionTreeRegressor(max_depth=4,min_samples_leaf=10).fit(X[tr],y[tr]).predict(X); check('CART tree equals scikit-learn',np.abs(a-LR.forest(X,y[tr],tr,ntree=1,mtry=p,minleaf=10,maxdepth=4,boot=0)).max()<1e-12)
    sk=lambda s:RandomForestRegressor(500,min_samples_leaf=5,max_features=1,random_state=s).fit(X[tr],y[tr]).predict(X[te]); a,b=sk(1),sk(2); m=LR.forest(X,y[tr],tr,ntree=500,mtry=1,minleaf=5)[te]; r=lambda u,v:np.sqrt(np.mean((u-v)**2)); check('forest close to scikit-learn',r(a,m)<2*r(a,b),'rms difference %.3f, between two scikit-learn seeds %.3f'%(r(a,m),r(a,b)))
    mu,sd=X[tr].mean(0),X[tr].std(0)
    for al,nm in ((1.,'lasso'),(.5,'elastic net')):
        _,c,i=LR.enet(X,y[tr],tr,al,coef=True); s=(Lasso(alpha=i[0],tol=1e-10,max_iter=100000) if al==1 else ElasticNet(alpha=i[0],l1_ratio=al,tol=1e-10,max_iter=100000)).fit((X[tr]-mu)/sd,y[tr]); check(nm+' equals scikit-learn',np.abs(s.coef_/sd-c).max()<1e-6)
    K_=LR.gram(X); q,(e,lam,*_)=LR.krr(X,y[tr],tr,K=K_,full=True); s=KernelRidge(alpha=lam*320,kernel='precomputed').fit(K_[np.ix_(tr,tr)],y[tr]-y[tr].mean()).predict(K_[:,tr])+y[tr].mean(); check('kernel ridge equals scikit-learn',np.abs(q-s).max()<1e-9)
    # gradient check of the network through its loss path: the loss falls and training is deterministic
    t=np.empty(120); u=LR.net(X,np.exp(f[tr]),tr,0,trace=t); check('network trains',t[-1]<t[0] and np.array_equal(u,LR.net(X,np.exp(f[tr]),tr,0)))
def engine():
    D=[('pairs',reciprocal4(),0,0),('cycle',cycle(4),0,0),('conventional',conventional(4),0,0),('tilted',conventional(4),4,0)]; r=Res(run(400000,400,4,10,D,law='chi2',seed=99,reduce=reduce_chunk),[d[0] for d in D])
    check('exchanged pairs over-reject by about one point',.7<100*r.diff('pairs','cycle','rej_hc3')[0]<1.3,'%.2f points'%(100*r.diff('pairs','cycle','rej_hc3')[0]))
    a,b=r.col('cycle','Soth').mean(),r.se('cycle','Soth'); check('cycle: pairwise score covariances vanish',abs(a)<4*b,'%.3f (%.3f)'%(a,b))
    a,b,s=r.mean('conventional','Smut'),r.mean('conventional','loo_true'),r.se('conventional','Smut'); check('influences that hold the pilot regression fixed explain 80 to 100 per cent of the covariance (Remark 3 explains the rest)',.8*a<b<1.02*a,'%.3f of %.3f'%(b,a)); check('tilting removes most of the covariance',r.rho_lin('tilted')[0]<.35*r.rho_lin('conventional')[0],'%.4f against %.4f'%(r.rho_lin('tilted')[0],r.rho_lin('conventional')[0]))
if __name__=='__main__': learners(); engine(); print('all checks passed')
