import numpy as np
from unrestricted_sr import sample_cg_direction
from sr_recycle_experimental import sample_cg_recycled
rng=np.random.default_rng(33)
D=rng.normal(size=(64,160))*.1
f=rng.normal(size=64);g=D.T@f
a,_=sample_cg_direction(D,g,f,.05,rank=16)
b,info=sample_cg_recycled(D,g,f,.05,rank=16,warm_parameter=a)
np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-5)
assert info['sr_recycle_used']
D2=D+.01*rng.normal(size=D.shape);f2=f+.01*rng.normal(size=len(f));g2=D2.T@f2
a2,base=sample_cg_direction(D2,g2,f2,.05,rank=16)
b2,info2=sample_cg_recycled(D2,g2,f2,.05,rank=16,warm_parameter=a)
np.testing.assert_allclose(a2,b2,atol=1e-5,rtol=1e-5)
print('PASS fixed shift residual; synthetic cold/warm iterations',base['cg_iterations'],info2['cg_iterations'],info2['sr_recycle_initial_residual'])
