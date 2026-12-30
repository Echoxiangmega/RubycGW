"""Check the unit-endpoint one-hop minor against an independent dense construction."""
import numpy as np
from fullpf_transitions import _single_hop_minor,_pf_inplace


def test_unit_endpoint_contraction():
    rng=np.random.default_rng(5519)
    nf,ns=18,36
    worst=0.
    for rank in (1,2,3):
        for k in range(200):
            iv=rng.normal(size=(nf,nf))+1j*rng.normal(size=(nf,nf))
            inv=iv-iv.T
            hv=rng.normal(size=(ns,ns))+1j*rng.normal(size=(ns,ns))
            h=hv-hv.T
            gt=rng.normal(size=(nf,ns))+1j*rng.normal(size=(nf,ns))
            ui=np.zeros((6,8),np.int64);vi=np.zeros((6,10),np.int64)
            uc=np.zeros((6,8),complex);vc=np.zeros((6,10),complex)
            un=np.zeros(6,np.int64);vn=np.zeros(6,np.int64)
            small=np.empty((12,12),complex)
            ui[0,0]=rng.integers(nf);uc[0,0]=1.;un[0]=1
            vn[0]=rng.integers(1,11);vi[0,:vn[0]]=rng.integers(ns,size=vn[0])
            vc[0,:vn[0]]=rng.normal(size=vn[0])+1j*rng.normal(size=vn[0])
            for i in range(1,rank):
                un[i]=rng.integers(1,9);ui[i,:un[i]]=rng.choice(nf,size=un[i],replace=False)
                uc[i,:un[i]]=rng.normal(size=un[i])+1j*rng.normal(size=un[i])
                vn[i]=1;vi[i,0]=rng.integers(ns);vc[i,0]=1.
            # Deliberately permit repeated supports in V0 (same site in
            # source/destination orbital rows), as in actual Ruby moves.
            U=np.zeros((nf,rank),complex);V=np.zeros((ns,rank),complex)
            for i in range(rank):
                np.add.at(U[:,i],ui[i,:un[i]],uc[i,:un[i]])
                np.add.at(V[:,i],vi[i,:vn[i]],vc[i,:vn[i]])
            m=-np.eye(rank)-U.T@gt@V
            matrix=np.block([[U.T@inv@U,m],[-m.T,V.T@h@V]])
            ref=(-1)**(rank*(rank+1)//2)*_pf_inplace(matrix.copy(),2*rank)
            got=_single_hop_minor((ui,uc,un,vi,vc,vn,small),inv,gt,h,rank)
            err=abs(got-ref)/max(1.,abs(ref));worst=max(worst,err)
            assert err<1.e-10,(rank,err)
    print('single-hop rank 1/2/3 dense block, worst scaled error',worst,flush=True)

if __name__=='__main__':
    test_unit_endpoint_contraction()
