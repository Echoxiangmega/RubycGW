"""Full raw four-channel Gram transpose versus all ordered products."""
import itertools
import numpy as np
from test_slater_symmetry import setup
from fullpf_symmetry import projectors
from slater_projected import image_logs
from fullpf_projected_sampler import coherent_logs
from fullpf_kernels import parameters
from unrestricted_observables import OrderAccumulator
from fullpf_projected_correlations import plans
from slater_correlations_native import _corr

def test():
 for nf in (2,3):
    t,u,_=setup(nf);t.g._vmc_particle_number=nf
    rng=np.random.default_rng(99+nf);x=np.array([np.sort(rng.choice(t.g.Ns,nf,False)) for _ in range(20)])
    for sec in (projectors(t.g,'off','none'),projectors(t.g,'gamma','lg_A1'),projectors(t.g,'gamma','sg_A1' if nf%2==0 else 'lg_A1',True,.37)):
        # For odd particle count the signed gauge point action may have no
        # support on this finite chart; select nonzero roots only.
        ll=image_logs(t.prepare(u),sec,x);ok=np.isfinite(coherent_logs(ll,sec).real)
        if not ok.any():continue
        xx=x[ok];logs=ll[ok];w=np.ones(len(xx))/len(xx);p=t.prepare(u);s=parameters(p)
        acc=OrderAccumulator(t,w);sites,op,_,_=plans(t,acc,False,None)
        edges=np.asarray([(e.i,e.j) for e in t.g.edges],np.int64)
        for anchors in (np.arange(len(sites),dtype=np.int64),np.array([0],np.int64)):
            args=(s,xx,logs,sec.inverse,sec.coeff,sec.real,p.jconstant,sites,op,anchors,edges,w,False,getattr(sec,'gauge_mask',None))
            a=_corr(*args,False);b=_corr(*args,True)
            for z,y in zip(a,b):np.testing.assert_allclose(z,y,atol=2e-11,rtol=2e-10)
        print('PASS full-ordered vs mirror',nf,sec.description(),len(xx))
if __name__=='__main__':test()
