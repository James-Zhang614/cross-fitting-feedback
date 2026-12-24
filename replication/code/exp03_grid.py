"""Experiment 3: variance ledger over error laws, labels and cell sizes at n=1600, five folds; compared with 1 + (eta^2 + mu zeta^2) B/N."""
import sys, time, pickle, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cfbins import *; from reduce import *
K=5
DES=[('conv S',conventional(K),0,0),('ring S',ring(K),0,0),('oneway S',oneway(K),0,0),('fresh S',conventional(K),0,3),('conv T',conventional(K),4,0),('ring T',ring(K),4,0),('oneway T',oneway(K),4,0),('conv L',conventional(K),1,0),('ring L',ring(K),1,0),('conv D',conventional(K),2,0),('conv Q',conventional(K),3,0),('true',cycle(K),0,2)]
LAWS=[('normal','normal',0.),('chi2_10','chi2',10.),('chi2_3','chi2',3.),('chi2_1','chi2',1.),('ln0.5','lognormal',.5),('ln1.0','lognormal',1.),('t8','t',8.),('t4','t',4.)]
if __name__=='__main__':
    out={}
    for nm,law,par in LAWS:
        for B in (5,10,20,40,80):
            t=time.time(); c=run(60000,1600,K,B,DES,law=law,par=par,dgp=1,seed=303,reduce=reduce_chunk,chunk=500); r=Res(c,[d[0] for d in DES]); out[nm,B]=(r.a.astype('f4'),r.names)
            print(nm,B,'%.0fs'%(time.time()-t),' '.join('%s %.3f/%.3f/%.2f'%(d,r.mean(d,'err2')/r.mean('true','err2'),r.rho_lin(d)[0],100*r.mean(d,'rej_hc3')) for d in r.names),flush=True)
    pickle.dump(out,open('out/E3_grid.pkl','wb'))
