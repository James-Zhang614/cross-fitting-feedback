"""Quick package checks. --pilot adds the full paired experiment in an isolated directory."""
import argparse
from pathlib import Path
import shutil
import os
import sys
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT/'replication'


def run(folder,code,*args):
    cmd=[sys.executable,str(folder/'code'/code),*args]
    r=subprocess.run(cmd,check=True,text=True,cwd=folder,stdout=subprocess.PIPE,
                     env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
    print(r.stdout,end='',flush=True)
    return r.stdout


def compare(folder):
    rows=[]
    for file,n in [('pilot',39),('pilot_differences',12)]:
        def read(root):
            return pd.read_csv(root/'results'/(file+'.csv'))
        ref=read(PACKAGE)
        new=read(folder)
        if not ref.columns.equals(new.columns) or len(ref)!=len(new) or len(ref)!=n:
            raise ValueError('Different pilot dimensions')
        for key in ref:
            if pd.api.types.is_numeric_dtype(ref[key]):
                x,y=ref[key].to_numpy(),new[key].to_numpy()
                if not np.isfinite([x,y]).all():
                    raise ValueError('Missing or non-finite pilot value')
                ok=np.isclose(x,y,rtol=1.e-5,atol=1.e-8)
                rows.append([file,key,n,int(ok.sum()),max(abs(x-y)),int((x==y).sum())])
            elif not ref[key].equals(new[key]):
                raise ValueError(f'Row labels differ in {file}')
    df=pd.DataFrame(rows,columns=['file','column','cells','within_tolerance','max_absolute_difference','identical'])
    df.to_csv(ROOT/'pilot_verification.csv',index=False,float_format='%.10g')
    print(df.sum(numeric_only=True))
    if (df.cells!=df.within_tolerance).any():
        raise ArithmeticError('Pilot discrepancies, see pilot_verification.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        shutil.copytree(PACKAGE/'code',folder/'code',ignore=shutil.ignore_patterns('*.so','__pycache__'))
        shutil.copytree(PACKAGE/'results',folder/'results')
        (folder/'out').mkdir()
        log=run(folder,'tests.py')
        if 'all checks passed' not in log:
            raise RuntimeError('Incomplete test suite')
        # These are simulation diagnostics. Do not treat Monte Carlo estimates as proofs.
        run(folder,'check_identities.py')
        listing=run(folder,'paper_tables.py','--hash')
        if 'failed:' in listing or listing.count('## ')!=10:
            raise RuntimeError('Failed to build a table')
        real=pd.read_csv(folder/'results/real_data.csv')
        for labels,want in [(['convL','convS'],2.6),(['convD','convT'],.7)]:
            subset=real[real.method.isin(labels)]
            values=subset.hidden_share_blocks
            if (len(values)!=40 or not np.isfinite(values).all() or subset.duplicated(['data','learner']).any()
                or round(100*values.median(),1)!=want):
                raise ArithmeticError('Median hidden share check failed')
            print(labels,100*values.median())
        if args.pilot:
            # No pre-existing or downloaded pickle is loaded.
            shutil.rmtree(folder/'results')
            run(folder,'exp01_pilot.py')
            run(folder,'summarize.py','pilot')
            compare(folder)


if __name__=='__main__':
    main()
