"""Check actual Fock projectors, nontrivial ground sectors, and MC sum rules."""
from pathlib import Path
import itertools
import tempfile
import numpy as np
import run_unrestricted_vmc
from geometry import make_ring3_supercell
from core import FixedHamiltonian
from symmetry_projection import second_quantize_site_map
from fullpf_symmetry import projectors
from fullpf_sector_search import enumerate_sectors,overlap_screen
from run_unrestricted_vmc import geometry,make_trial,write_json
from run_fullpf_symmetry_stages import resolved
from run_fullpf_vap import digest

def test_exact():
    rng=np.random.default_rng(23)
    for t1,t2 in [(-.5,.5),(.5,.5)]:
        g=make_ring3_supercell(1,1,1.,t1,t2)
        H=FixedHamiltonian(g,2,2.5)
        h=H.operator.toarray();basis=np.eye(H.n)
        ps=[]
        for r in enumerate_sectors(g):
            sec=projectors(g,r['momentum'],r['point'])
            P=np.zeros((H.n,H.n),complex)
            for c,m in zip(sec.coeff,sec.forward):
                op=second_quantize_site_map(H.states,g.Ns,m)
                P[op.target_index,np.arange(H.n)]+=c*op.fermion_phase
            np.testing.assert_allclose(P,P.conj().T,atol=2e-12)
            np.testing.assert_allclose(P@P,P,atol=2e-12)
            np.testing.assert_allclose(P@h,h@P,atol=2e-12)
            ps.append(P)
        np.testing.assert_allclose(sum(ps),basis,atol=2e-12)
        for i,p in enumerate(ps):
            for q in ps[:i]:np.testing.assert_allclose(p@q,0,atol=2e-12)
        psi=rng.normal(size=H.n)+1j*rng.normal(size=H.n);psi/=np.linalg.norm(psi)
        w=np.array([np.vdot(psi,p@psi).real for p in ps]);n=np.array([np.vdot(h@psi,p@psi).real for p in ps])
        np.testing.assert_allclose(w.sum(),1,atol=1e-12)
        np.testing.assert_allclose(n.sum(),np.vdot(psi,h@psi).real,atol=1e-12)
        assert min(n[w>1e-12]/w[w>1e-12]) <= n.sum()+1e-12
        # Full exact spectrum reconstructed from orthogonal blocks.
        vals=[]
        for p in ps:
            w,U=np.linalg.eigh(p)
            if np.any(w>.5):
                u=U[:,w>.5];vals.extend(np.linalg.eigvalsh(u.conj().T@h@u))
        np.testing.assert_allclose(np.sort(vals),np.linalg.eigvalsh(h),atol=1e-10)
        print('PASS Fock projectors, completeness, orthogonality, [P,H], full ED spectrum',g.Ns,t1,t2,len(ps),flush=True)

def test_mc():
    cfg=dict(geometry='ring3',L1=1,L2=1,t=1.,t1=-.5,t2=.5,nf=2,filling='1/9',
             V=2.5,ansatz='pfaffian',backflow='none',jastrow_shells=2,trial_kind='fullpf_only',
             pf_engine='fused',kernel_backend='numba',pf_threads=1,random_kind='mixed',seed='normal')
    g,nf=geometry(cfg);t=make_trial(g,nf,cfg)
    theta=np.random.default_rng(9).normal(size=t.nparam)*.1
    a=resolved(dict(chains=4,samples=16,eval_samples=16,order_samples=16,
                    threads=1,micro=2,raw_burn=4,eval_burn=4,eval_thin=1,batch=4))
    rows=enumerate_sectors(g)
    out=overlap_screen(t,theta,cfg,rows,a,32,23)
    assert out['weight_completeness_max']<1e-8
    assert out['energy_completeness_max']<1e-8
    print('PASS real raw MC all-sector shared screen',out['weight_completeness_max'],out['energy_completeness_max'],flush=True)
    # Write a real completed raw fixture for a standalone entry-point test.
    raw=Path('/tmp/sector_vmc_fixture/raw');raw.mkdir(parents=True,exist_ok=True)
    cfg.update(Ns=g.Ns,Nf=nf,steps=0)
    write_json(raw/'config.json',cfg)
    write_json(raw/'summary.json',dict(Ns=g.Ns,Nf=nf,steps_completed=0,
            E_per_site=out['raw_energy_per_site'],final_parameter_sha256=digest(theta),
            **{k:v for k,v in cfg.items() if k in ('geometry','L1','L2','t','t1','t2','V','backflow','jastrow_shells','seed','ansatz')}))
    np.savez(raw/'final_params.npz',theta=theta)

if __name__=='__main__':
    test_exact();test_mc()

def test_node_safe_numerator():
    from fullpf_sector_search import image_hpsi_over_raw
    from fullpf_projected_sampler import image_logs
    cfg=dict(geometry='ring3',L1=1,L2=1,t=1.,t1=-.5,t2=.5,nf=2,filling='1/9',
             V=2.5,ansatz='pfaffian',backflow='none',jastrow_shells=2,trial_kind='fullpf_only',
             pf_engine='fused',kernel_backend='numba',pf_threads=1,random_kind='mixed',seed='normal')
    g,nf=geometry(cfg);t=make_trial(g,nf,cfg);H=FixedHamiltonian(g,nf,2.5)
    # A single nonzero Fock amplitude: exact zeros under image operations
    # can nevertheless have nonzero H psi and MUST enter P(H psi).
    F=np.zeros((g.Ns,g.Ns),complex);F[0,1]=1;F[1,0]=-1
    theta=t.pack(F,np.zeros(t.nj),np.zeros(t.nb,complex));prep=t.prepare(theta)
    x=np.array([[0,1]],np.int64);ident=projectors(g,'off','none')
    base=image_logs(prep,ident,x)[:,0]
    bit=np.uint64((1<<(g.Ns-1))|(1<<(g.Ns-2)));i=int(np.searchsorted(H.states,bit))
    psi=np.zeros(H.n,complex);psi[i]=np.exp(base[0]);hpsi=H.operator@psi
    miss=0
    for row in enumerate_sectors(g):
        sec=projectors(g,row['momentum'],row['point']);logs=image_logs(prep,sec,x)
        hr=image_hpsi_over_raw(t,theta,prep,sec,x,logs,base,2.5,4)
        from fullpf_projected import image_energy_logs
        signed,local=image_energy_logs(prep,sec,x,2.5,4)
        fused=image_hpsi_over_raw(t,theta,prep,sec,x,signed,base,2.5,4,local)
        np.testing.assert_allclose(fused,hr,atol=1e-11)
        assert np.all(~np.isfinite(local[~np.isfinite(signed.real)]))
        got=(hr@sec.coeff)[0]
        ref=sum(c*second_quantize_site_map(H.states,g.Ns,m).apply(hpsi)[i] for c,m in zip(sec.coeff,sec.forward))/psi[i]
        np.testing.assert_allclose(got,ref,atol=1e-11)
        miss+=int(np.any(~np.isfinite(logs.real) & (abs(hr)>1e-10)))
    assert miss>0
    print('PASS exact sparse nodal Pfaffian: PHpsi numerator at images with psi=0',miss,flush=True)

if __name__=='__main__':
    test_node_safe_numerator()

def test_two_sector_shortlist():
    from fullpf_sector_search import select_shortlist,conjugate_sector_pairs
    g=make_ring3_supercell(1,1,1.,-.5,.5)
    rows=enumerate_sectors(g)
    pairs=conjugate_sector_pairs(rows)
    k=next(r for r in rows if r['momentum']=='1/3,1/3' and r['point']=='lg_A2')
    kp=next(r for r in rows if r['momentum']=='2/3,2/3' and r['point']=='lg_A2')
    assert pairs[k['id']]==kp['id'] and pairs[kp['id']]==k['id']
    for r in rows:
        r.update(weight=.001,weight_error=.001,pav_E_per_site=None,pav_E_per_site_error=None)
    k.update(weight=.7,pav_E_per_site=-.34,pav_E_per_site_error=.001)
    kp.update(weight=.15,pav_E_per_site=-.341,pav_E_per_site_error=.001)
    gamma=next(r for r in rows if r['momentum']=='0,0' and r['point']=='lg_E1')
    gamma.update(weight=.12,pav_E_per_site=-.33,pav_E_per_site_error=.001)
    selected=select_shortlist(rows,2)
    assert [r['id'] for r in selected]==[k['id'],gamma['id']]
    assert selected[0]['tr_partner']==kp['id']
    assert len(select_shortlist(rows,0))==len(rows)
    print('PASS dominant + competitive TR-distinct shortlist, exhaustive mode retained')

if __name__=='__main__':
    test_two_sector_shortlist()
