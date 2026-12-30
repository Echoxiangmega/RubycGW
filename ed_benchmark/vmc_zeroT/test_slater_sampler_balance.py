"""Stationarity check of optional balanced/factorized determinant sampler."""
import itertools
import numpy as np
from test_slater_symmetry import setup
from fullpf_symmetry import projectors
from fullpf_projected_sampler import coherent_logs
from slater_projected import SlaterSampler,image_logs,evaluate

def test_stationary():
    t,theta,_=setup(2);theta[2*t.norb]=-1.;t.pf_threads=3
    allx=np.array(list(itertools.combinations(range(t.g.Ns),t.nf)),np.int64)
    for sec in (projectors(t.g,'off','none'),projectors(t.g,'gamma','none',True,.2)):
        ll=image_logs(t.prepare(theta),sec,allx)
        p=coherent_logs(ll,sec);w=np.exp(2*(p.real-np.max(p.real)));w/=w.sum()
        obs=np.array([x[0]//3==x[1]//3 for x in allx],float)
        support=w>0;el=evaluate(t,theta,sec,allx[support],ll[support],4.)[0].real
        true=np.array([w@obs,w[support]@el])
        for b,l,g in ((0.,False,False),(.4,False,False),(.4,True,True)):
            c=SlaterSampler(t,sec,744,16,12,balanced_probability=b,local_filter=l,global_filter=g)
            x,logs,st=c.draw(theta,8192,100,1)
            e=evaluate(t,theta,sec,x,logs,4.)[0].real
            val=np.array([x[:,0]//3==x[:,1]//3,e]).reshape(2,-1,16).mean(axis=1)
            mean=val.mean(axis=1);sem=val.std(axis=1,ddof=1)/4
            z=abs(mean-true)/np.maximum(sem,1e-8)
            print(sec.real,b,l,g,'exact',true,'MC',mean,'SE',sem,'z',z,'acceptance',st['inner_acceptance'])
            assert np.max(z)<6.0

if __name__=='__main__':
    test_stationary()
    print('PASS exact finite-state stationary means')
