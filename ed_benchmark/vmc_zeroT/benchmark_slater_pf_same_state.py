#!/usr/bin/env python3
"""Compare determinant and Pf kernels on the identical embedded wavefunction.
No pairing optimization. Derivative dimensions differ, so only local energy
(and the independently tested physical correlators) must agree exactly."""
import argparse,time,json
import numpy as np
from test_slater_periodic_chart import chart_setup
from slater_correlations import embedded
from fullpf_symmetry import projectors
from slater_projected import image_logs,SlaterSampler,evaluate
from fullpf_projected_sampler import image_logs as pf_logs
from fullpf_projected import evaluate as pf_eval

def timed(f,repeats):
    f();ts=[]
    for _ in range(repeats):
        st=time.perf_counter();r=f();ts.append(time.perf_counter()-st)
    return float(np.median(ts)),r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=int,default=128);p.add_argument('--chains',type=int,default=8)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--micro',type=int,default=55)
    p.add_argument('--geometries',nargs='+',default=['1x1','2x1','2x2']);p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args()
    for geom in a.geometries:
        l1,l2=map(int,geom.split('x'));t,c,tp,r,_=chart_setup(l1,l2,22*l1*l2,'random_0005')
        t.pf_threads=a.threads;q=c.lift(tp);pf,f=embedded(t,q);pf.pf_threads=a.threads
        for mom in ('off',r['target_momentum']):
            sec=projectors(t.g,mom,'none')
            # Full physical projector, same image count for both kernels.
            x,sl,_=SlaterSampler(t,sec,2026,a.chains,a.micro).draw(q,a.samples,2,1)
            pl=pf_logs(pf.prepare(f),sec,x)
            # Compare signed image amplitudes up to machine phase precision.
            np.testing.assert_allclose(np.exp(sl-pl),1.,rtol=2e-7,atol=2e-7)
            se,val=timed(lambda:evaluate(t,q,sec,x,sl,4.),a.repeats)
            pe,pval=timed(lambda:pf_eval(pf,f,sec,x,pl,4.),a.repeats)
            np.testing.assert_allclose(val[0],pval[0],rtol=2e-7,atol=2e-7)
            sg,_=timed(lambda:evaluate(t,q,sec,x,sl,4.,True),a.repeats)
            pg,_=timed(lambda:pf_eval(pf,f,sec,x,pl,4.,True),a.repeats)
            print(json.dumps(dict(Ns=t.g.Ns,Nf=t.nf,threads=a.threads,samples=a.samples,images=len(sec.coeff),
                   momentum=mom,Slater_params=t.nparam,PF_params=pf.nparam,
                   Slater_energy=se,PF_energy=pe,Slater_E_gradient=sg,PF_E_gradient=pg,
                   max_energy_difference=float(np.max(abs(val[0]-pval[0]))))),flush=True)
if __name__=='__main__':main()
