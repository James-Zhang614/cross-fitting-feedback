"""Turns the raw output in out/ into the CSV files in results/. Every rate is in per cent; columns that end in _se are Monte Carlo standard errors.
usage: python summarize.py [pilot|growth|ledger|learners|averages|first|checks|real ...]   (all by default)"""
import os, sys, glob, re, pickle, numpy as np, pandas as pd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from reduce import Res, NAMES, Z
def load(f): return {k:Res(list(a.astype(float)),nm) for k,(a,nm) in pickle.load(open('out/'+f,'rb')).items()}
def ratio(a,b):
    r=a.mean()/b.mean(); return r,(a-r*b).std(ddof=1)/len(a)**.5/abs(b.mean())
def binrow(r,d,ref='True weights'):
    q=dict(design=d,rej=100*r.mean(d,'rej_hc3'),rej_se=100*r.se(d,'rej_hc3'),rej_corrected=100*r.mean(d,'rej_loo'),rej_corrected_se=100*r.se(d,'rej_loo'))
    q['variance_vs_true'],q['variance_vs_true_se']=ratio(r.col(d,'err2'),r.col(ref,'err2')); q['variance_over_hc3'],q['variance_over_hc3_se']=r.calib(d); q['hidden_share'],q['hidden_share_se']=r.rho_lin(d)
    q['sd']=r.mean(d,'err2')**.5; q['mean_length']=r.mean(d,'len_hc3'); q['mean_t']=r.mean(d,'t_mean'); return q
def save(rows,name): d=pd.DataFrame(rows); os.makedirs('results',exist_ok=True); d.to_csv('results/%s.csv'%name,index=False,float_format='%.6g'); print('results/%s.csv'%name,d.shape); return d
def pilot():
    rows=[];dif=[]
    for law,r in load('E1_pilot.pkl').items():
        for d in r.names:
            q=dict(law=law,**binrow(r,d)); np_=4 if d.startswith('Recip') else 12; q['pair_product']=(r.mean(d,'Smut')+(0 if np_==4 else r.mean(d,'Soth')))/np_
            c=(r.col(d,'Smut')+(0 if np_==4 else r.col(d,'Soth')))/np_; q['pair_product_se']=c.std(ddof=1)/len(c)**.5; rows.append(q)
        for a,b in (('Reciprocal pairs','Cycle'),('Conventional','Fresh, three folds'),('Reciprocal, tilted','Cycle, tilted'),('Conventional','Conventional, tilted')):
            m,s=r.diff(a,b,'rej_hc3'); dif.append(dict(law=law,first=a,second=b,difference=100*m,difference_se=100*s))
    save(rows,'pilot'); save(dif,'pilot_differences')
def growth(): save([dict(law=k[0],n=k[1],**binrow(r,d)) for k,r in load('E2_regime.pkl').items() for d in r.names],'growing_sample')
COEF={'normal':'Normal','chi2_10':'chi2, 10 d.f.','chi2_3':'chi2, 3 d.f.','chi2_1':'chi2, 1 d.f.','ln0.5':'Log-normal, s=0.5','ln1.0':'Log-normal, s=1','t8':'t, 8 d.f.','t4':'t, 4 d.f.'}
def ledger():
    lab=pd.read_csv('results/labels.csv').set_index('law'); rows=[]
    for (law,B),r in load('E3_grid.pkl').items():
        for d in r.names:
            q=dict(law=law,cells=B,**binrow(r,d,'true'))
            if d!='true':
                des,l=d.split(); N=640 if des in('ring','oneway') else 1280; c=lab.loc[COEF[law]]; h={'S':'sq','T':'tilt','L':'log','D':'dec','Q':'sq'}[l]; e,z=c[h+'_eta2'],c[h+'_zeta2']; e,z=(e-z,0.) if l=='Q' else (e,z);   # Q: square minus skewness times residual
                mu=1. if des in('conv','ring') else 0.; D=B/N
                q.update(eta2=e,zeta2=z,complexity=D,predicted_variance=1+(e+mu*z)*D,predicted_share=mu*z*D/(1+e*D))
            rows.append(q)
    save(rows,'ledger')
def merged():
    """one entry per setting and learner; files whose tag starts with _extra hold further replications of the same setting"""
    g={}
    for f in sorted(glob.glob('out/ml_*.npz')):
        m=re.match(r'out/ml_(.+)_([a-z0-9]+)_(\d+)_(\d+)_([a-z]+)(_.*)?\.npz$',f); dgp,law,n,p,ln,tag=m.groups(); tag=re.sub('_extra.*','',tag or ''); g.setdefault((dgp,law,int(n),int(p),ln,tag[1:]),[]).append(np.load(f))
    for k,zs in g.items():
        des=[]; [des.append(str(d)) for z in zs for d in z['des'] if str(d) not in des]; nq=max(z['A'].shape[2] for z in zs); A=[]
        for z in zs:
            a=np.full((len(z['A']),len(des),nq),np.nan); own=[des.index(str(d)) for d in z['des']]; a[:,own,:z['A'].shape[2]]=z['A']; A.append(a)
        yield dict(zip(('dgp','law','n','p','learner','tag'),k)),des,np.concatenate(A)
def corr2(law,label):
    """squared correlation zeta^2/eta^2 between a natural label and the error, from results/labels.csv; None where the law is not tabulated"""
    if law=='signs': return 0.
    l={'chi2':'chi2_3','lognormal':'ln1.0','t4':'t4','normal':'normal'}.get(law)
    if l is None: return np.nan
    if l in('t4','normal'): return 0.
    c=pd.read_csv('results/labels.csv').set_index('law').loc[COEF[l]]; return c['sq_zeta2']/c['sq_eta2'] if label=='S' else c['log_zeta2']/c['log_eta2']
def learners():
    rows=[];dif=[]
    for base,des,B in merged():
        ln=base['learner']; N=[d for d in des if d.startswith(ln+' conv')][0][-1]; rj={}
        def corrected(a,c): return np.abs(a[:,0])>Z*np.sqrt(a[:,1]+np.maximum(a[:,c],0))
        for d in des:
            ok=np.isfinite(B[:,des.index(d),0]); a=B[ok,des.index(d)]; tr=B[ok,des.index('true'),0]**2; ol=B[ok,des.index('ols')]; R=len(a); s=np.sqrt(a[:,1]); r=np.abs(a[:,0])>Z*s; full=lambda x:(lambda v:(v.__setitem__(ok,x),v)[1])(np.full(len(B),np.nan)); rj[d]=full(r)
            q=dict(base,design=d,reps=R,rej=100*r.mean(),rej_se=100*r.std()/R**.5)
            for c,nm,ms in ((2,'_folds',4),(11,'_blocks',12),(9,'_single',10)):
                u=np.isfinite(a[:,c]) if a.shape[1]>c else np.zeros(R,bool)      # further replications do not have every correction
                if u.any():
                    y=a[u]; x=corrected(y,c); w=np.full(R,np.nan); w[u]=x; rj[d+' corrected'+nm]=full(w); q.update({'rej_corrected'+nm:100*x.mean(),'rej_corrected%s_se'%nm:100*x.std()/len(y)**.5,'length_corrected'+nm:2*Z*np.sqrt(y[:,1]+np.maximum(y[:,c],0)).mean(),'estimated_share_sd'+nm:(y[:,c]/y[:,1]).std()}); q['hidden_share'+nm],q['hidden_share%s_se'%nm]=ratio(y[:,ms],y[:,3])
            q['hidden_share_direct'],q['hidden_share_direct_se']=ratio(a[:,5],a[:,3]); q['variance_vs_true'],q['variance_vs_true_se']=ratio(a[:,0]**2,tr); q['variance_vs_ols'],q['variance_vs_ols_se']=ratio(a[:,0]**2,ol[:,0]**2); q['variance_over_hc3'],q['variance_over_hc3_se']=ratio(a[:,0]**2,a[:,1]); q['mean_length']=2*Z*s.mean(); q['instability']=a[:,13].mean() if a.shape[1]>13 else np.nan; q['reciprocity']=a[:,12].mean()/a[:,14].mean() if a.shape[1]>14 and np.isfinite(a[:,14]).all() else np.nan; q['predicted_share']=corr2(base['law'],N)*q['instability']/(1+q['instability']) if d==ln+' conv '+N else np.nan; q['length_vs_ols']=s.mean()/np.sqrt(ol[:,1]).mean(); q['shorter_than_ols']=100*(a[:,1]<ol[:,1]).mean(); q['rmse']=(a[:,0]**2).mean()**.5; q['bias']=a[:,0].mean(); q['bias_se']=a[:,0].std()/R**.5; rows.append(q)
        C=ln+' conv '+N
        for a,b in ((C,ln+' oneway '+N),(C,ln+' ring '+N),(ln+' ring '+N,ln+' oneway '+N),(C,ln+' fresh '+N),(C,C+' corrected_folds'),(C,C+' corrected_blocks'),(C,C+' corrected_single'),(ln+' fresh '+N,'true'),(ln+' oneway '+N,'true'),(C,ln+' conv '+('T' if N=='S' else 'D')),(C,'true'),(ln+' conv '+('T' if N=='S' else 'D'),'true')):
            if a in rj and b in rj: x=100*(rj[a]-rj[b]); x=x[np.isfinite(x)]; dif.append(dict(base,first=a,second=b,reps=len(x),difference=x.mean(),difference_se=x.std()/len(x)**.5))
    save(rows,'learners'); save(dif,'learner_differences')
def averages():
    """simple averages over the learners of a setting, each learner with all of its data sets. Data set r is the same for all learners, so the standard errors
    are computed from the sum of its influences on the estimates of all learners. Variances are relative to least squares."""
    g={}; rows=[]
    for base,des,B in merged(): g.setdefault((base['dgp'],base['law'],base['n'],base['p'],base['tag']),[]).append((base['learner'],des,B))
    for k,L in list(g.items()):      # learners with further replications also get averages of their own
        R=max(len(B) for *_,B in L); M=[x for x in L if len(x[2])==R]
        if k[4]=='' and len(M)<len(L): g[k[:4]+('most replications',)]=M
    for k,L in g.items():
        R=max(len(B) for *_,B in L); I={}
        def put(nm,m,ok,x): v=np.zeros(R); v[np.flatnonzero(ok)]=(x-x.mean())/len(x); I.setdefault(nm,[]).append((m,v))
        for ln,des,B in L:
            N=[d for d in des if d.startswith(ln+' conv')][0][-1]
            for nm,d in (('conv',' conv '+N),('oneway',' oneway '+N),('fresh',' fresh '+N),('ring',' ring '+N),('own',' own '+N),('dec',' conv '+('T' if N=='S' else 'D'))):
                if ln+d not in des: continue
                a=B[:,des.index(ln+d)]; ok=np.isfinite(a[:,0]); a=a[ok]; o=B[ok,des.index('ols'),0]**2
                r=100.*(np.abs(a[:,0])>Z*np.sqrt(a[:,1])); put('rej '+nm,r.mean(),ok,r); v=a[:,0]**2; q=v.mean()/o.mean(); put('variance '+nm,q,ok,(v-q*o)/o.mean())
                ok=ok&np.isfinite(B[:,des.index(ln+d),2]); a=B[ok,des.index(ln+d)]
                if len(a): r=100.*(np.abs(a[:,0])>Z*np.sqrt(a[:,1]+np.maximum(a[:,2],0))); put('rej corrected '+nm,r.mean(),ok,r); q=a[:,4].mean()/a[:,3].mean(); put('share '+nm,q,ok,(a[:,4]-q*a[:,3])/a[:,3].mean())
        n=len(L); J={q:(np.mean([m for m,_ in v]),sum(x for _,x in v)/n) for q,v in I.items() if len(v)==n}; base=dict(zip(('dgp','law','n','p','tag'),k),learners=n,reps=min(len(B) for *_,B in L),reps_max=R)
        for q,(m,x) in J.items(): rows.append(dict(base,quantity=q,value=m,se=(x**2).sum()**.5))
        for a,b in (('conv','fresh'),('conv','oneway'),('ring','oneway'),('conv','dec'),('conv','corrected conv'),('own','conv')):
            if 'rej '+a in J and 'rej '+b in J: rows.append(dict(base,quantity='rej %s - %s'%(a,b),value=J['rej '+a][0]-J['rej '+b][0],se=((J['rej '+a][1]-J['rej '+b][1])**2).sum()**.5))
    save(rows,'learner_averages')
def first():
    """tilted labels with the first stage fitted to the training folds themselves, relative to out-of-fold first stages on the same data sets"""
    rows=[]; g={(b['learner'],b['tag']):(d,B) for b,d,B in merged() if (b['dgp'],b['law'],b['n'],b['p'])==('multi','chi2',400,5) and b['tag'] in('','insample')}
    for (ln,tag),(d,B) in g.items():
        if tag!='insample': continue
        e,C=g[ln,'']; q,se=ratio(B[:,d.index(ln+' conv T'),0]**2,C[:len(B),e.index(ln+' conv T'),0]**2); rows.append(dict(learner=ln,reps=len(B),variance_ratio=q,variance_ratio_se=se))
    save(rows,'first_stage')
def checks():
    rows=[]
    for k,(a,nm) in pickle.load(open('out/E5_checks.pkl','rb')).items():
        a=a.astype(float)
        if k[0] in('K','flip'):
            r=Res(list(a),nm); rows+=[dict(check={'K':'folds','flip':'skewness changes sign'}[k[0]],value=k[1],**binrow(r,d,'true')) for d in nm]
        elif k[0]=='corr': m=100*a.mean(0); e=100*a.std(0,ddof=1)/len(a)**.5; rows+=[dict(check='corrections, '+w,value='K=%d, n=%d'%k[1],design='conv S',rej=m[i],rej_se=e[i],hidden_share=None if i==0 else m[j]/100,estimated_share_sd=None if i==0 else (m[j+1]/100-(m[j]/100)**2)**.5) for i,j,w in ((0,0,'none'),(1,3,'single observations'),(2,5,'whole folds'))]
        elif k[0]=='splits': rows+=[dict(check='averaged splits',value=k[1],design=d,rej=100*a[:,j,0].mean(),rej_se=100*a[:,j,0].std(ddof=1)/len(a)**.5,rej_corrected=100*a[:,j,1].mean(),sd=a[:,j,2].mean()**.5) for j,d in enumerate(nm)]
        else: rows+=[dict(check='bootstrap, '+w,value=k[1],design=d,rej=100*a[:,j,i].mean(),rej_se=100*a[:,j,i].std(ddof=1)/len(a)**.5) for j,d in enumerate(nm) for i,w in enumerate(['normal critical value','random signs','Mammen multipliers','pairs within folds'])]
    save(rows,'checks')
def real():
    """over random divisions into folds: median estimate, average variance and average correction"""
    d=pd.read_csv('out/real_splits.csv'); rows=[]
    for (nm,ln,me),g in d.groupby(['data','learner','method']):
        v=g.v.mean(); q=dict(data=nm,learner=ln,method=me,splits=len(g),estimate=g.b.median(),estimate_sd=g.b.std(),se=v**.5,se_vs_ols=(v/d[(d.data==nm)&(d.learner==ln)&(d.method=='ols')].v.mean())**.5)
        for c in ('folds','blocks','single'): q['hidden_share_'+c]=g[c].mean()/v; q['hidden_share_%s_se'%c]=g[c].std()/v/len(g)**.5
        q['se_corrected']=(v+max(g.blocks.mean(),0))**.5; rows.append(q)
    save(rows,'real_data')
if __name__=='__main__':
    for f in sys.argv[1:] or ('pilot','growth','ledger','learners','averages','first','checks','real'): globals()[f]()
