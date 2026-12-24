"""Experiment 1: the pilot design of the proposal (n=400, four folds, ten bins) with four million paired data sets per error law."""
import sys, time, pickle, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cfbins import *; from reduce import *
DES=[('Own sample',own(4),0,0),('Reciprocal pairs',reciprocal4(),0,0),('Cycle',cycle(4),0,0),('Fresh, one fold',cycle(4),0,3),('Conventional',conventional(4),0,0),('Fresh, three folds',conventional(4),0,3),('Sequential',sequential(4),0,0),
     ('Reciprocal, tilted',reciprocal4(),4,0),('Cycle, tilted',cycle(4),4,0),('Conventional, tilted',conventional(4),4,0),('Conventional, log',conventional(4),1,0),('OLS',cycle(4),0,1),('True weights',cycle(4),0,2)]
if __name__=='__main__':
    out={}
    for law in ('chi2','signs','normal'):
        t=time.time(); c=run(4000000,400,4,10,DES,law=law,seed=11,reduce=reduce_chunk); r=Res(c,[d[0] for d in DES]); out[law]=(r.a.astype('f4'),r.names); print(law,'%.0fs'%(time.time()-t),flush=True)
        for d in r.names: print('  %-20s rej %.3f(%.3f) corrected %.3f | sd %.5f calib %.4f | rho lin %.4f slope %.4f contrast %.4f | pair %.3f'%(d,100*r.mean(d,'rej_hc3'),100*r.se(d,'rej_hc3'),100*r.mean(d,'rej_loo'),r.mean(d,'err2')**.5,r.calib(d)[0],r.rho_lin(d)[0],r.rho(d)[0],r.rho(d,True)[0],(r.mean(d,'Smut')/4 if d.startswith('Recip') else (r.mean(d,'Smut')+r.mean(d,'Soth'))/12)),flush=True)
    pickle.dump(out,open('out/E1_pilot.pkl','wb'))
