import itertools
import numpy as np
from types import SimpleNamespace
from remeasure_vmc_commuted_cv import corrected_frames,choose_frames,fraction_predictions,choose_stratified_frames,stratum_variances,stratum_allocation
def test():
 rng=np.random.default_rng(23);chains=8;frames=64
 index=np.tile(np.arange(128),4);rng.shuffle(index);cheap=rng.normal(size=128);exact=cheap+rng.normal(size=128)*.2
 p=SimpleNamespace(index=index);x=exact[index]
 allsel=np.repeat(np.arange(frames)[:,None],chains,axis=1)
 v,_=corrected_frames(p,cheap,exact,allsel);np.testing.assert_allclose(v,x,atol=1e-13)
 vals=[]
 for i in range(1000):
  sel=choose_frames(frames,chains,.25,np.random.default_rng(i))
  y,_=corrected_frames(p,cheap,exact,sel);vals.append(y.mean())
 assert abs(np.mean(vals)-x.mean())<5*np.std(vals,ddof=1)/np.sqrt(len(vals))
 # Exhaust every independent 2-of-4 correction roster in two
 # chains. Distinct frame occurrences can share a root.
 p2=SimpleNamespace(index=np.array([0,1,2,0,1,2,0,1]))
 cc=np.array([.2,-.4,1.1]);ee=np.array([.7,-.2,.9])
 allv=[]
 for a,b in itertools.product(itertools.combinations(range(4),2),repeat=2):
  v,_=corrected_frames(p2,cc,ee,np.array([a,b]).T);allv.append(v.mean())
 np.testing.assert_allclose(np.mean(allv),ee[p2.index].mean(),rtol=0,atol=1e-14)
 p1=fraction_predictions(100,250,.083,.002,[.125,.25,.5])
 fp2=fraction_predictions(100,250,.083,.8,[.125,.25,.5])
 assert p1[0]['correction_fraction']==.125 and fp2[0]['correction_fraction']==.5
 # Two strata per chain, choose one of first two and both in second.
 # Exhaust all four independent rosters and exact inverse inclusion weights.
 avg=[]
 for i,j in itertools.product(range(2),repeat=2):
  sel=np.array([[i,j],[2,2],[3,3]])
  mult=np.array([[2.,2.],[1.,1.],[1.,1.]])
  v,_=corrected_frames(p2,cc,ee,sel,mult);avg.append(v.mean())
 np.testing.assert_allclose(np.mean(avg),ee[p2.index].mean(),rtol=0,atol=1e-14)
 leak=np.arange(8).reshape(4,2)
 assert stratum_allocation([2,2],[1.,9.],3).tolist()==[1,2]
 for seed in range(8):
  sel,mult=choose_stratified_frames(4,2,.75,leak,[1.,9.],np.random.default_rng(seed))
  assert np.all(sel[0]<2) and np.all(sel[1:]==[[2,2],[3,3]])
  np.testing.assert_array_equal(mult,[[2.,2.],[1.,1.],[1.,1.]])
 print('PASS exact full-fraction replay, exhaustive uniform/stratified HT means and independent pilot fraction allocation')
if __name__=='__main__':test()
