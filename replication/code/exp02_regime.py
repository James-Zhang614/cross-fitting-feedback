"""Experiment 2: cell size fixed, number of cells growing with n (B = n/40). Limits of the studentized slope by training design."""
import sys, time, pickle, os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cfbins import *; from reduce import *
K=5
DES=[('Own sample',own(K),0,0),('Conventional',conventional(K),0,0),('Ring',ring(K),0,0),('One-way',oneway(K),0,0),('Sequential',sequential(K),0,0),('Fresh data',conventional(K),0,3),
     ('Conventional, log',conventional(K),1,0),('Conventional, decor. log',conventional(K),2,0),('Conventional, tilted',conventional(K),4,0),('Fresh data, tilted',conventional(K),4,3),('True weights',cycle(K),0,2)]
def main(laws=('chi2','signs'),budget=8e8,ns=(200,400,800,1600,3200,6400,12800)):
    out={}
    for law in laws:
        for n in ns:
            R=int(min(2e6,budget/n)); ch=max(50,min(2000,int(8e5/n))); t=time.time()
            c=run(R,n,K,n//40,DES,law=law,seed=202,chunk=ch,reduce=reduce_chunk); r=Res(c,[d[0] for d in DES]); out[law,n]=(r.a.astype('f4'),r.names)
            print(law,n,R,'%.0fs'%(time.time()-t),' '.join('%s %.2f/%.2f'%(d,100*r.mean(d,'rej_hc3'),100*r.mean(d,'rej_loo')) for d in r.names),flush=True)
            pickle.dump(out,open('out/E2_regime.pkl','wb'))
if __name__=='__main__': main()
