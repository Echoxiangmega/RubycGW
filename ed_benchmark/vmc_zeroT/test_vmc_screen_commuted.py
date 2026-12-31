"""Exact finite-support PAV comparison including nodes and a finite cutoff."""
import numpy as np
from test_slater_symmetry import setup
from fullpf_symmetry import projectors
from fullpf_sector_search import enumerate_sectors
from slater_projected import image_logs,screen
from vmc_screen_commuted import screen_commuted,guard_reason
from slater_correlations import embedded
class Fixed:
    def __init__(self,t,theta,x):
        self.chains=4;self.sector=projectors(t.g,'off','none')
        self.occ=x
        if t.ansatz=='pfaffian':
            from fullpf_projected_sampler import image_logs as pf_logs
            self.logs=pf_logs(t.prepare(theta),self.sector,x)
        else:self.logs=image_logs(t.prepare(theta),self.sector,x)
        assert np.isfinite(self.logs.real).all()
    def draw(self,theta,samples,burn,thin):
        assert samples==len(self.occ)
        return self.occ.copy(),self.logs.copy(),{}
def test():
    t,_,_=setup(2);t.g._vmc_particle_number=2
    assert guard_reason({"sectors":[{"status":"resolved","pav_E_per_site":-0.3,"pav_E_per_site_error":0.02,"id":"weak"}]},t)
    assert guard_reason({"sectors":[{"status":"resolved","pav_E_per_site":-0.3,"pav_E_per_site_error":0.001,"id":"strong"}]},t) is None
    q=np.zeros((t.g.Ns,2),complex);q[0,0]=1;q[1,1]=1;q[2,0]=.5
    theta=t.pack(q)
    # Exact 4:1 normalized support, same counts on every independent chain.
    x=np.repeat(np.array([[0,1]]*4+[[1,2]]),4,axis=0)
    for gauge in (False,True):
        rows=enumerate_sectors(t.g,gauge,2)
        ref=screen(t,theta,rows,4.,len(x),Fixed(t,theta,x),0,1)
        pf,pf_theta=embedded(t,theta)
        for trial,u in ((t,theta),(pf,pf_theta)):
            for cutoff in (-np.inf,-.6):
                got=screen_commuted(trial,u,rows,4.,len(x),Fixed(trial,u,x),0,1,None,cutoff)
                np.testing.assert_allclose([z['weight'] for z in got['sectors']],[z['weight'] for z in ref['sectors']],atol=1e-10)
                np.testing.assert_allclose([z['numerator_per_site'] for z in got['sectors']],[z['numerator_per_site'] for z in ref['sectors']],atol=1e-10)
                assert got['node_hops']>0
                print('PASS',trial.ansatz,gauge,cutoff,'node hops',got['node_hops'],'signed Fock numerator exact')
if __name__=='__main__':test()
