#!/usr/bin/env python3
"""Matched same-state exact full-image vs Bloch character quotient timings."""
import argparse,json
from time import perf_counter
import numpy as np
from test_slater_periodic_chart import chart_setup
from fullpf_symmetry import projectors
from slater_projected import SlaterSampler,image_logs,evaluate

def timing(f,repeats):
    f();a=[]
    for _ in range(repeats):
        st=perf_counter();r=f();a.append(perf_counter()-st)
    return float(np.median(a)),r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=int,default=256);p.add_argument('--chains',type=int,default=8)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--micro',type=int,default=55)
    p.add_argument('--repeats',type=int,default=2);a=p.parse_args()
    for l1,l2,nf in [(2,1,44),(2,2,88)]:
        t,c,tp,r,_=chart_setup(l1,l2,nf,'random_0005');t.pf_threads=a.threads;q=c.lift(tp)
        full=projectors(t.g,r['target_momentum'],'none');reduced=c.quotient(full)
        f=SlaterSampler(t,full,2026,a.chains,a.micro);g=SlaterSampler(t,reduced,2026,a.chains,a.micro)
        tf,(x,lf,_)=timing(lambda:f.draw(q,a.samples,1,1),a.repeats)
        tg,_=timing(lambda:g.draw(q,a.samples,1,1),a.repeats)
        lr=image_logs(t.prepare(q),reduced,x)
        ef,(e,z,j)=timing(lambda:evaluate(t,q,full,x,lf,4.,True),a.repeats)
        eg,(ee,zz,jj)=timing(lambda:evaluate(t,q,reduced,x,lr,4.,True,chart=c),a.repeats)
        de=float(np.max(abs(e-ee)));dz=max(float(np.max(abs(c.fold_derivative(z[i,:t.norb])-zz[i,:c.norb]))) for i in range(len(x)))
        assert de<1e-6 and dz<1e-6
        print(json.dumps(dict(Ns=t.g.Ns,Nf=t.nf,samples=a.samples,chains=a.chains,threads=a.threads,micro=a.micro,
          full_images=len(full.coeff),quotient_images=len(reduced.coeff),full_parameters=t.nparam,reduced_parameters=c.nparam,
          sampling_full=tf,sampling_quotient=tg,gradient_full=ef,gradient_quotient=eg,energy_max_abs_error=de,gradient_max_abs_error=dz)),flush=True)
if __name__=='__main__':main()
