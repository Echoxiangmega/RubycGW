"""Verify cached occupancy and local backflow rows against full recomputation."""
import numpy as np
from test_fullpf_exact_speedups import _case
from fullpf_periodic_projection import lift
from fullpf_kernels import parameters,_row_data,_empty_site,_balanced_site,proposals,balance_choices,_chain
from fullpf_kernels import _local_rows,_empty_on_filled,_balanced_on_filled

def test_row_and_proposals():
    for shape in ((1,1),(2,1),(2,2)):
        full,p,theta,rng=_case(*shape,seed=984)
        s=parameters(full.prepare(lift(full,p,theta)));ns=full.g.Ns;nf=full.nf
        for no_bf in (False,True):
            if no_bf:s=(s[0],np.arange(ns,dtype=np.int64)[:,None],np.zeros((ns,1),complex),*s[3:])
            for k in range(20):
                x=rng.choice(ns,nf,replace=False);n=np.zeros(ns,bool);n[x]=True
                r=_row_data(s,x);ry=np.empty_like(r);scratch=np.empty(ns,bool)
                slot=int(rng.integers(nf));src=x[slot];rank=int(rng.integers(ns-nf));u=float(rng.random())
                dst=_empty_on_filled(n,rank)
                assert dst==_empty_site(x,scratch,rank)
                assert _balanced_on_filled(src,n,u)==_balanced_site(x,src,scratch,u)
                y=x.copy();y[slot]=dst;n[src]=False;n[dst]=True
                _local_rows(s,x,r,y,ry,n,slot)
                np.testing.assert_array_equal(ry,_row_data(s,y))
                np.testing.assert_array_equal(r,_row_data(s,x))
                # Balanced idle path must be exact too.
                n[src]=True;n[dst]=False
                _local_rows(s,x,r,x,ry,n,slot)
                np.testing.assert_array_equal(ry,r)
            x=np.sort(rng.choice(ns,nf,replace=False));micro=55;frames=8
            slots,empty,gi,repl,logu=proposals(rng,1,frames*micro,ns,nf,.08)
            for prob,filters in ((0.,False),(.4,True)):
                bal=balance_choices(rng,slots.shape,prob,.08)[0]
                common=(s,x,slots[0],empty[0],gi[0],repl,logu[0],micro,0,1,frames)
                fast=_chain(*common,False,bal,filters,filters)
                dense=_chain(*common,True,bal,filters,filters)
                np.testing.assert_array_equal(fast[0],dense[0])
                assert fast[2:5]==dense[2:5]
                assert fast[7:]==dense[7:]
            print(ns,'backflow',not no_bf,'rows and proposal replay exact',flush=True)
if __name__=='__main__':test_row_and_proposals()
