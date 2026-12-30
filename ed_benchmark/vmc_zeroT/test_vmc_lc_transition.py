"""Validate mixed LC transition including projected nodes against exact Fock."""
import numpy as np
from unrestricted_ansatz import FullSpaceTrial,ExactProblem,primitive_geometry
from fullpf_gauge_symmetry import gauge_projectors,gauge_sectors
from test_fullpf_gauge_symmetry import fock_projector
from slater_correlations import embedded
from remeasure_vmc_pair_bridge import prepare_state
from remeasure_vmc_lc_transition import local_lc,node_lc,mixture_components,lc_geometry,diagonal_modes,real_doublet_diagnostic
from observables import op_sum

def check(sparse=False):
    nf=2;g=primitive_geometry(2,2,1.,-.5,.5);g._vmc_particle_number=nf
    problem=ExactProblem(g,nf,4.);occ=problem.occ;lookup={tuple(x):i for i,x in enumerate(occ)}
    t=FullSpaceTrial(g,nf,'slater',True,2);t.slater_shells=2;t.pf_threads=1
    rng=np.random.default_rng(22)
    if sparse:
        Q=np.zeros((g.Ns,nf),complex);Q[0,0]=1;Q[3,1]=1
    else:Q,_=np.linalg.qr(rng.normal(size=(g.Ns,nf))+1j*rng.normal(size=(g.Ns,nf)))
    u=t.pack(Q);raw=np.exp(t.logpsi(occ,u));u2=u
    if sparse:
        QQ=np.zeros((g.Ns,nf),complex);QQ[1,0]=1;QQ[3,1]=1;u2=t.pack(QQ)
    raw2=np.exp(t.logpsi(occ,u2))
    sites,op,sign,norm=lc_geometry(t)
    def L(v):
        js=np.column_stack([op_sum(v,problem.H.states,g.Ns,[(op[ti,i,j,0],[('+',int(lp[i])),('-',int(lp[j]))])
                           for i in range(3) for j in range(3)]) for ti,lp in enumerate(sites)])
        return np.column_stack([js.sum(1),js@sign])/norm
    states=[];states2=[]
    for row in gauge_sectors(g,nf):
        if row['momentum']!='0,0' or not row['point'].startswith('sg_'):continue
        sec=gauge_projectors(g,'gamma',row['point'],nf)
        P=fock_projector(sec,occ,lookup);v=P@raw;w=P@raw2
        if np.linalg.norm(v)>1e-9:states.append((sec,v))
        if np.linalg.norm(w)>1e-9:states2.append((sec,w))
    # Select a genuinely nonzero transition if possible.
    pairs=[(abs(v.conj()@L(w)[:,1]),i,j) for i,(p,v) in enumerate(states) for j,(q,w) in enumerate(states2) if p.point!=q.point]
    if not pairs:raise AssertionError('Need two nonzero projected states')
    _,i,j=max(pairs);p,v=states[i];q,w=states2[j]
    assert abs(v.conj()@L(w)[:,1])>1e-7
    # Cross different ansatz representations, both exact same raw Slater determinant.
    pf,f=embedded(t,u2);ca={'ansatz':'slater'};cb={'ansatz':'pfaffian'}
    sa=(ca,t,u,p,p.description());sb=(cb,pf,f,q,q.description())
    pa=prepare_state(sa,occ);pb=prepare_state(sb,occ)
    ids=pa[1].reshape(-1);np.testing.assert_array_equal(pa[0][ids],occ)
    np.testing.assert_allclose(np.exp(pa[3][ids]),v,atol=1e-10);np.testing.assert_allclose(np.exp(pb[3][ids]),w,atol=1e-10)
    Z0=np.vdot(v,v).real;Z1=np.vdot(w,w).real;z=np.log(Z1/Z0)
    A=local_lc(sa,pa);B=local_lc(sb,pb);nA=node_lc(sa,pa,pb,-z);nB=node_lc(sb,pb,pa,z)
    if sparse:assert np.max(abs(nA))+np.max(abs(nB))>1e-7
    a,b,c=mixture_components(pa[3],pb[3],A,B,nA,nB,z,z)
    prob=.5*(abs(v)**2/Z0+abs(w)**2/Z1)
    exp=v.conj()@L(w)/np.sqrt(Z0*Z1)
    np.testing.assert_allclose(prob@b[ids],exp,atol=2e-8)
    np.testing.assert_allclose(prob@c[ids],exp,atol=2e-8)
    np.testing.assert_allclose(prob@a[ids],np.vdot(v,w)/np.sqrt(Z0*Z1),atol=2e-8)
    diag=diagonal_modes(t,occ);assert np.max(abs(diag[:,4]))<1e-12
    np.testing.assert_allclose(prob@(a[ids,None]*diag),(v.conj()*w)@diag/np.sqrt(Z0*Z1),atol=2e-8)
    print('PASS mixed LC Fock',p.point,q.point,'sparse',sparse,'nodes',np.sum(~pa[4]),np.sum(~pb[4]),
          'LC opposite',exp[1],'errors',np.max(abs(prob@b[ids]-exp)),np.max(abs(prob@c[ids]-exp)),flush=True)
def check_doublet():
    a=dict(projection=dict(q=[0,.5],point='sg_A1',time_reversal=True,gauge_compensated=True),prior_E_per_site=-.3,prior_error_per_site=.01)
    b=dict(projection=dict(q=[0,.5],point='sg_B1',time_reversal=True,gauge_compensated=True),prior_E_per_site=-.32,prior_error_per_site=.01)
    d=real_doublet_diagnostic(dict(source_a=a,source_b=b,LC_opposite=dict(real=0,imag=.6,abs_error=.02)))
    assert abs(d['positive_current_relative_phase']+np.pi/2)<1e-12
    assert abs(d['trial_superposition_E_per_site']+.31)<1e-12
    assert abs(d['nominal_cost_above_lower_parent']-.01)<1e-12
    b['projection']['point']='lg_B1';assert real_doublet_diagnostic(dict(source_a=a,source_b=b,LC_opposite=dict(real=0,imag=.6))) is None
    print('PASS distinct real central sectors: LC-carrying trial superpositions and mean energy')
if __name__=='__main__':check();check(sparse=True);check_doublet()
