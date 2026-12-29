"""Signed Fock-space and sampler tests for unrestricted Pfaffian VAP."""
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial, ExactProblem, primitive_geometry
from geometry import make_ring3_supercell
from symmetry_projection import second_quantize_site_map
from fullpf_symmetry import projectors
from fullpf_projected_sampler import ProjectedSampler, image_logs, coherent_logs
from fullpf_projected import evaluate, sr_system, ProjectedPool


def system(nf=4, backflow=True):
    g = make_ring3_supercell(1,1,1.,-.5,.5)
    t = FullSpaceTrial(g,nf,backflow=backflow,kernel_backend='numba')
    th = np.random.default_rng(601).normal(size=t.nparam)*.11
    return t,th,ExactProblem(g,nf,2.4)


def fock(t,problem,sec):
    ops = [second_quantize_site_map(problem.H.states,t.g.Ns,p) for p in sec.forward]
    def project(v):
        a = sum(c*u.apply(v) for c,u in zip(sec.coeff,ops))
        return a.real if sec.real else a
    return project


@pytest.mark.parametrize('q,point,tr', [
    ('gamma','A1',False), ('gamma','A2',True), ('gamma','E',False),
    ('K','c3+',False), ('Kp','A2',False), ('off','none',True)])
def test_projected_fock_energy_and_gradient(q,point,tr):
    t,th,p = system()
    sec = projectors(t.g,q,point,tr,.37 if tr else 0.)
    project = fock(t,p,sec)
    def state(u):
        return project(np.exp(t.logpsi(p.occ,u)))
    raw = np.exp(t.logpsi(p.occ,th))
    a = project(raw)
    h = p.H.operator
    np.testing.assert_allclose(h@a,project(h@raw),atol=1.e-12)
    if not tr:
        np.testing.assert_allclose(project(a),a,atol=1.e-12)
    if q != 'off':
        tr1 = second_quantize_site_map(p.H.states,t.g.Ns,t.g.translate((1,0)))
        np.testing.assert_allclose(tr1.apply(a),np.exp(-2j*np.pi*sec.q[0])*a,atol=1.e-12)
    logs = image_logs(t.prepare(th),sec,p.occ)
    np.testing.assert_allclose(np.exp(coherent_logs(logs,sec)),a,atol=1.e-12)
    keep = np.flatnonzero(abs(a)>1.e-7)[::23]
    el,z,j = evaluate(t,th,sec,p.occ[keep],logs[keep],2.4,True,batch=5)
    np.testing.assert_allclose(el*a[keep],(h@a)[keep],atol=1.e-11)
    w = abs(a[keep])**2
    w /= w.sum()
    design,grad,force = sr_system(t,sec,w,el,z,j)
    direction = np.random.default_rng(1).normal(size=len(th))
    eps = 1.e-6
    dl = (state(th+eps*direction)-state(th-eps*direction))[keep]/(2*eps*a[keep])
    dl = np.sqrt(w)*(dl-w@dl)
    ref = dl.real if tr else np.r_[dl.real,dl.imag]
    np.testing.assert_allclose(design@direction,ref,rtol=5.e-7,atol=2.e-8)
    np.testing.assert_allclose(grad@direction,ref@force,rtol=5.e-7,atol=2.e-8)


def test_raw_image_nodes_have_nonzero_hpsi_and_cofactors():
    t,th,p = system(2,False)
    th[:2*t.norb] = 0.
    th[0],th[3],th[t.norb+7] = 1.,-.3,.5
    s = projectors(t.g,'K')
    project = fock(t,p,s)
    def state(x):
        return project(np.exp(t.logpsi(p.occ,x)))
    a = state(th)
    keep = abs(a)>1.e-8
    logs = image_logs(t.prepare(th),s,p.occ[keep])
    assert np.any(~np.isfinite(logs.real))
    el,z,j = evaluate(t,th,s,p.occ[keep],logs,2.4,True)
    np.testing.assert_allclose(el*a[keep],(p.H.operator@a)[keep],atol=1.e-11)
    pair = evaluate(t,th,s,p.occ[keep],logs,2.4,probes=2,paired=True,
                    offsets=np.random.default_rng(3456).random((len(el),2)))[0]
    np.testing.assert_allclose(pair,np.column_stack((el,el)),atol=1.e-11)
    d = np.random.default_rng(31).normal(size=len(th))
    der = (state(th+1.e-6*d)-state(th-1.e-6*d))/2.e-6
    np.testing.assert_allclose(np.hstack([z,1j*z,j])@d*a[keep],der[keep],atol=1.e-9)


def test_forbidden_combinations():
    g = primitive_geometry(2,2)
    for args in [('K','none'),('M','c3'),('gamma','c3+',True)]:
        with pytest.raises(ValueError):
            projectors(g,*args)
    with pytest.raises(ValueError,match='Time reversal'):
        projectors(make_ring3_supercell(1,1),'K','none',True)
    assert len(projectors(make_ring3_supercell(2,2),'gamma','A1').coeff) == 72
    assert len(projectors(primitive_geometry(6,6),'gamma','A2').coeff) == 216


@pytest.mark.parametrize('direct,span',[(True,1),(False,1),(False,2)])
def test_projected_markov_distribution(direct,span):
    t,th,p = system(2)
    sec = projectors(t.g,'K','c3+')
    a = fock(t,p,sec)(np.exp(t.logpsi(p.occ,th)))
    prob = abs(a)**2/np.vdot(a,a).real
    sampler = ProjectedSampler(t,sec,313,8,5,direct,global_probability=.15,correction_span=span)
    occ,logs,stats = sampler.draw(th,32000,128,2)
    assert stats['outer_steps'] == (128*8+32000*2)//span
    assert stats['raw_hops'] == (128*8+32000*2)*(1 if direct else 5)
    assert 0 < stats['moved'] <= stats['acceptance'] <= 1
    pool = ProjectedPool(sec,occ,logs)
    np.testing.assert_array_equal(pool.occ[pool.index],occ)
    np.testing.assert_allclose(logs[:10],image_logs(t.prepare(th),sec,occ[:10]))
    ids = np.searchsorted(p.H.states,(1 << (t.g.Ns-1-occ)).sum(1))
    hist = np.bincount(ids,minlength=len(prob))/len(occ)
    assert .5*np.abs(hist-prob).sum() < .065
    assert hist[prob<1.e-24].sum() == 0.


def test_raw_screening_orbit_identity_and_tr_phase():
    from screen_fullpf_sectors import plan,orbit_weights
    t,th,p = system(2)
    analysis = plan(t.g,True)
    prob = p.evaluate(t,th)
    logs = image_logs(t.prepare(th),analysis[0],p.occ)
    data = orbit_weights(analysis,logs)
    for i,name in enumerate(['gamma','K','Kp']):
        w = data[(i,'none')][0]
        np.testing.assert_allclose(sum(data[i,r][0] for r in ('A1','A2','E')),w,atol=1.e-12)
        for r in ('none','A1','A2','E'):
            x,amp = data[i,r]
            vec = fock(t,p,projectors(t.g,name,r))(prob.psi)
            np.testing.assert_allclose(prob.weights@x,np.linalg.norm(vec)**2,atol=1.e-12)
            if i==0 and amp is not None:
                tr = fock(t,p,projectors(t.g,name,r,True,.31))(prob.psi)
                proj = np.real(np.exp(.31j)*amp)
                np.testing.assert_allclose(prob.weights@(proj**2),tr@tr,atol=1.e-12)


def test_vap_warmstart_and_resume(tmp_path):
    from run_fullpf_vap import main
    from measure_fullpf_order import read_parameters
    import json
    raw = tmp_path/'raw'
    raw.mkdir()
    model = dict(geometry='ring3',L1=1,L2=1,nf=4,t=1.,t1=-.5,t2=.5,
                 filling='2/9',V=2.4,ansatz='pfaffian',backflow='bond',
                 jastrow_shells=4,trial_kind='fullpf_only')
    (raw/'config.json').write_text(json.dumps(model))
    _,theta,_ = system()
    np.savez(raw/'final_params.npz',theta=theta)
    def train(src,dst,steps,*extra):
        return main([str(src),'--output',str(dst),'--steps',str(steps),'--samples','48',
                     '--chains','4','--burn','3','--eval-samples','64','--eval-burn','8',
                     '--point','A2','--lr','.005',*extra])
    root = tmp_path/'first'
    second = tmp_path/'second'
    train(raw,root,1)
    summary = train(raw,root,3,'--resume')
    whole = train(raw,second,3)
    assert summary['updates']==3
    assert summary['E_per_site']==whole['E_per_site']
    assert summary['final_parameter_sha256']==whole['final_parameter_sha256']
    assert not np.array_equal(theta,read_parameters(root,False)[1])
    with pytest.raises(ValueError,match='Cannot resume'):
        train(raw,root,4,'--resume','--tr')
    pav = train(root,tmp_path/'pav',0,'--tr')
    assert pav['final_parameter_sha256']==summary['final_parameter_sha256']
    assert pav['E_imag']==0.
    from measure_fullpf_vap import main as measure
    from project_fullpf_mode import project
    from analyze_fullpf_order import load_point
    output = tmp_path/'pair'
    pair = measure([str(tmp_path/'pav'),'--output',str(output),'--samples','64',
                    '--chains','4','--eval-burn','8','--seed','9127'])
    assert load_point(output)['sampling_seed']==9127
    checked = project(output,[output])
    held = checked['projections'][0]
    assert held['sampling_seed']==9127 and held['chains']==2
    assert held['projection']==checked['reference_projection']==pav['projection']
    assert held['theta_sha256']==summary['final_parameter_sha256']
    assert held['m2']==pytest.approx(pair['sc_m2_cv'],abs=1.e-12)
    with pytest.raises(ValueError,match='fresh remeasurements'):
        project(output,[output],independent=True)
    np.testing.assert_array_equal(np.load(raw/'final_params.npz')['theta'],theta)

@pytest.mark.parametrize('tr',[True,False])
def test_probe_conditional_expectation(tr):
    """Integrate every interval of the systematic offset, without MC noise."""
    from fullpf_projected_sampler import _parts
    from fullpf_projected import probe_weights
    t,th,p = system(4)
    s = projectors(t.g,'gamma','A2',tr)
    x = p.occ[[177]]
    logs = image_logs(t.prepare(th),s,x)
    a = _parts(logs[0],s.coeff,s.real)[0]
    size = abs(a)
    size[np.argmax(size)] = 0.
    budget = 4
    boundaries = np.unique(np.r_[0.,(-np.cumsum(size)*(budget-1)/sum(size))%1,1.])
    u = (boundaries[1:]+boundaries[:-1])/2
    prob = np.diff(boundaries)
    w = np.stack([probe_weights(a,budget,h) for h in u])
    np.testing.assert_allclose(prob@w,a,atol=1.e-14)
    np.testing.assert_allclose(w.sum(axis=1),a.sum(),atol=1.e-14)
    exact = evaluate(t,th,s,x,logs,2.4,True)
    offsets = np.column_stack((u,u))
    sampled = evaluate(t,th,s,x.repeat(len(u),0),logs.repeat(len(u),0),2.4,True,
                       probes=budget,offsets=offsets)
    for ref,val in zip(exact,sampled):
        np.testing.assert_allclose(prob@val,ref[0],atol=1.e-12)
    # Both estimates must separately integrate to the complete energy.
    paired = evaluate(t,th,s,x.repeat(len(u),0),logs.repeat(len(u),0),2.4,
                      paired=True,probes=budget,offsets=offsets)[0]
    np.testing.assert_allclose(prob@paired,np.repeat(exact[0],2),atol=1.e-12)
    # Independent streams: changing E offsets must not affect d log Phi.
    offsets[:,0] = .33
    fixed = evaluate(t,th,s,x.repeat(len(u),0),logs.repeat(len(u),0),2.4,True,
                     probes=budget,offsets=offsets)
    np.testing.assert_allclose(fixed[0],fixed[0][0],atol=1.e-12)
    paired = evaluate(t,th,s,x.repeat(len(u),0),logs.repeat(len(u),0),2.4,
                      paired=True,probes=budget,offsets=offsets)[0]
    np.testing.assert_allclose(paired[:,0],fixed[0],atol=1.e-12)
    np.testing.assert_allclose(paired[:,1],sampled[0],atol=1.e-12)
    for ref,val in zip(sampled[1:],fixed[1:]):
        np.testing.assert_allclose(ref,val,atol=1.e-12)

@pytest.mark.parametrize('q,point,tr,node',[
    ('gamma','A2',True,False), ('K','E',False,False), ('K','none',False,True)])
def test_projected_order_vs_explicit_fock_transitions(q,point,tr,node):
    from fullpf_kernels import parameters
    from fullpf_projected_order import projected_accumulate
    from fullpf_order import reference_accumulate,layout
    t,th,p = system(2 if node else 4,not node)
    if node:
        th[:2*t.norb]=0.
        th[0],th[3],th[7]=1.,-.3,.5
    sec = projectors(t.g,q,point,tr)
    vec = fock(t,p,sec)(np.exp(t.logpsi(p.occ,th)))
    class ExactState:
        def logpsi(self,x):
            ids = np.searchsorted(p.H.states,(1 << (t.g.Ns-1-x)).sum(1))
            with np.errstate(divide='ignore'):
                return np.log(vec[ids].astype(complex))
    prep = t.prepare(th)
    bonds,dr,_ = layout(t.g,'ab')
    extra = 6*np.arange(t.g.num_cells)[:,None,None]+np.array([[[0,1],[1,2],[0,2]]])
    bonds = np.concatenate([bonds,extra],axis=1)
    x = p.occ[abs(vec)>1.e-6][:8]
    ids = np.tile(np.arange(t.g.num_cells),(len(x),1))
    logs = image_logs(prep,sec,x)
    raw = np.zeros((t.g.Ns,t.g.Ns),complex)
    ref = np.zeros_like(raw)
    pair,rho = projected_accumulate(parameters(prep),x,ids,bonds,dr,raw,None,
        logs,sec.inverse,sec.coeff,sec.real,prep.jconstant,0,np.zeros(len(x)))
    expected = reference_accumulate(ExactState(),x,ids,bonds,dr,ref)
    assert len(x)>0 and abs(pair).sum()>0
    for a,b in zip((pair,rho,raw),(*expected,ref)):
        np.testing.assert_allclose(a,b,atol=1.e-10)

def test_upper_triangle_pivots_and_local_backflow_hopping():
    from fullpf_kernels import (parameters,_row_data,_matrix,_inverse,_products,
                                _hop_support,_energy,_logpf_upper)
    from unrestricted_ansatz import logpf_batch
    rng = np.random.default_rng(226)
    for nf in (2,6,22,50,88):
        m = rng.normal(size=(nf,nf))+1j*rng.normal(size=(nf,nf))
        a = m-m.T
        b = a.copy()
        b[np.tril_indices(nf)] = np.nan
        actual = _logpf_upper(b)
        expected = logpf_batch(a[None])[0]
        assert abs(np.exp(actual-expected)-1)<2.e-10
    assert np.isneginf(_logpf_upper(np.zeros((8,8),complex)).real)
    t = FullSpaceTrial(primitive_geometry(6,6),78,backflow=True,kernel_backend='numba')
    theta = .06*rng.normal(size=t.nparam)
    prep = t.prepare(theta)
    s = parameters(prep)
    local = _hop_support(s,t.edge_i,t.edge_j)
    assert len(local[0]) < t.g.Ns**2//8
    for _ in range(2):
        x = rng.choice(t.g.Ns,t.nf,replace=False)
        r = _row_data(s,x)
        inv,safe = _inverse(_matrix(s,x,r))
        assert safe
        gt,h = _products(s,x,r,inv,False)
        gt2,partial = _products(s,x,r,inv,False,local)
        np.testing.assert_allclose(gt2,gt,atol=1.e-10)
        idx = (local[0],local[1])
        np.testing.assert_allclose(partial[idx],h[idx],atol=1.e-10)
        _,hpair = _products(s,x,r,inv,True,local)
        np.testing.assert_allclose(hpair,h,atol=1.e-10)
        # Check every Hamiltonian hop independently, with the unsorted slots.
        energy,hop = _energy(s,x[None],t.edge_i,t.edge_j,t.edge_t,4.,True)
        index = np.full(t.g.Ns,-1)
        index[x] = np.arange(len(x))
        valid = (index[t.edge_i]>=0)!=(index[t.edge_j]>=0)
        i,j = t.edge_i[valid],t.edge_j[valid]
        target = np.tile(x,(len(i),1))
        target[np.arange(len(i)),np.maximum(index[i],index[j])] = np.where(index[i]>=0,j,i)
        direct = np.exp(prep.logpsi(target)-prep.logpsi(x[None])[0])
        np.testing.assert_allclose(hop[0,valid].sum(axis=1),direct,atol=2.e-9)
        n = np.bincount(x//3)
        np.testing.assert_allclose(energy[0],2*(n@(n-1))+t.edge_t[valid]@direct,atol=2.e-9)

def test_two_stage_global_balance_and_replay():
    from fullpf_kernels import _chain,parameters
    t,th,p = system()
    prep = t.prepare(th)
    rng = np.random.default_rng(2703)
    # Uniform independent proposals, with both positive and negative dJ.
    idx = rng.integers(len(p.occ),size=701)
    x = p.occ[idx]
    j = prep.jastrow(x)
    log = prep.logabspsi(x)
    logu = np.log(rng.random(len(x)-1))
    k = 0
    expected = []
    for n,u in enumerate(logu,1):
        dj = j[n]-j[k]
        df = log[n]-log[k]-dj
        forward = min(0.,2*dj)+min(0.,2*df)
        reverse = min(0.,-2*dj)+min(0.,-2*df)
        assert abs(forward-reverse-2*(log[n]-log[k]))<1.e-12
        if u < forward:
            k = n
        expected.append(x[k])
    zero = np.zeros(len(logu),int)
    for dense in (True,False):
        actual = _chain(parameters(prep),x[0],zero,zero,np.arange(len(logu)),
                        x[1:],logu,1,0,1,len(logu),dense,np.empty(0),True)[0]
        np.testing.assert_array_equal(actual,expected)

@pytest.mark.parametrize('nodes',[False,True])
def test_fixed_spin_spatial_projection(nodes):
    """Full 18 x 18 two-particle Hilbert space, complex hopping and onsite U."""
    from fullpf_spin_projection import projected_spin_draw,projected_spin_energy,projected_spin_draw_energy
    g = make_ring3_supercell(1,1,1.,-.5,.5)
    l = g.Ns
    rng = np.random.default_rng(473)
    x = np.array([(i,l+j) for i in range(l) for j in range(l)])
    pair = rng.normal(size=(l,l))+1j*rng.normal(size=(l,l))
    if nodes:
        pair[:6,:] = 0.
    z = np.zeros_like(pair)
    f = np.block([[z,pair],[-pair.T,z]])
    s = (f,np.arange(2*l)[:,None],np.zeros((2*l,1),complex),1./l,
         np.zeros(f.shape),np.zeros(len(f)))
    i,j = [np.array([getattr(e,key) for e in g.edges]) for key in ('i','j')]
    v = np.array([g.t[e.kind]+.13j for e in g.edges])
    hop = np.r_[i,i+l],np.r_[j,j+l],np.r_[v,v.conj()]
    onsite = np.arange(l),l+np.arange(l),np.full(l,3.)
    h = np.zeros_like(pair)
    h[i,j] = v
    h += h.conj().T.copy()
    sector = projectors(g,'K')
    a = sum(c*pair[p][:,p] for c,p in zip(sector.coeff,sector.inverse))
    ref = h@a+a@h.conj().T+3*np.diag(np.diag(a))
    local = projected_spin_energy(s,x,1,sector,hop,onsite,threads=2)
    np.testing.assert_allclose(local*a.ravel(),ref.ravel(),atol=1.e-11)
    with pytest.raises(ValueError,match='coupling'):
        projected_spin_energy(s,x,1,sector,hop,tuple(v[:1] for v in onsite))
    with pytest.raises(ValueError,match='spinless'):
        projected_spin_energy(s,x,1,projectors(g,'gamma','none',True),hop,onsite)
    starts = x[rng.choice(len(x),8)]
    occ,final,stats = projected_spin_draw(s,starts,1,sector,rng,2500,64,2,threads=2,
                                          global_probability=.1,global_filter=True,
                                          correction_span=2 if nodes else 1)
    index = occ[:,0]*l+occ[:,1]-l
    hist = np.bincount(index,minlength=len(x))/len(occ)
    assert .5*np.linalg.norm(hist-abs(a.ravel())**2/np.vdot(a,a).real,1)<.10
    np.testing.assert_array_equal(final,occ[-len(starts):])
    a_proj = a.ravel()
    kw = dict(burn=7,thin=3,threads=2,global_filter=True,local_filter=True,correction_span=2)
    a,b,c = projected_spin_draw(s,starts,1,sector,np.random.default_rng(7462),32,**kw)
    aa,bb,cc,el = projected_spin_draw_energy(
        s,starts,1,sector,np.random.default_rng(7462),32,hop,onsite,chunk=7,**kw)
    np.testing.assert_array_equal(aa,a)
    np.testing.assert_array_equal(bb,b)
    assert cc.pop('unique')==len(np.unique(a,axis=0))<len(a)
    assert cc==c
    index = a[:,0]*l+a[:,1]-l
    np.testing.assert_allclose(el,local[index],atol=1.e-11)
    np.testing.assert_allclose(el,ref.ravel()[index]/a_proj[index],atol=1.e-11)

@pytest.mark.parametrize('nodes',[True,False])
def test_screen_energy_all_irreps_against_ed(nodes):
    from screen_fullpf_sectors import plan,orbit_weights
    from fullpf_sector_energy import orbit_action
    t,th,p = system(2,False)
    if nodes:
        th[:2*t.norb] = 0.
        th[0],th[3],th[t.norb+7] = 1.,-.3,.5
    raw = p.evaluate(t,th)
    mask = abs(raw.psi)>0.
    occ = p.occ[mask]
    a = plan(t.g,True)
    logs = image_logs(t.prepare(th),a[0],occ)
    weights = orbit_weights(a,logs)
    data = orbit_action(t,th,2.4,a,occ,logs,raw.local[mask])
    for i,q in enumerate(('gamma','K','Kp')):
        for name in ('none','A1','A2','E'):
            vec = fock(t,p,projectors(t.g,q,name))(raw.psi)
            norm = np.vdot(vec,vec)
            ref = np.vdot(vec,p.H.operator@vec)
            e,r = data[i,name]
            wt = weights[i,name][0]
            np.testing.assert_allclose(raw.weights[mask]@wt,norm,atol=1.e-11)
            np.testing.assert_allclose(raw.weights[mask]@r,norm,atol=1.e-11)
            np.testing.assert_allclose(raw.weights[mask]@e,ref,atol=1.e-11)

def test_screen_noncommuting_point_and_translation():
    from screen_fullpf_sectors import plan,orbit_weights
    from fullpf_sector_energy import orbit_action
    g = primitive_geometry(2,2)
    t = FullSpaceTrial(g,2,kernel_backend='numba')
    th = np.random.default_rng(312).normal(size=t.nparam)*.05
    p = ExactProblem(g,2,1.7)
    raw = p.evaluate(t,th)
    a = plan(g,True)
    logs = image_logs(t.prepare(th),a[0],p.occ)
    data = orbit_action(t,th,1.7,a,p.occ,logs,raw.local)
    for (i,name),(w,_) in orbit_weights(a,logs).items():
        q = ','.join(map(str,a[2][i]))
        vec = fock(t,p,projectors(g,q,name))(raw.psi)
        np.testing.assert_allclose(raw.weights@w,np.vdot(vec,vec),atol=1.e-11)
        np.testing.assert_allclose(raw.weights@data[i,name][0],
                                   np.vdot(vec,p.H.operator@vec),atol=1.e-11)

@pytest.mark.parametrize('tr',[False,True])
def test_mapped_projected_derivatives_match_in_memory(tmp_path,tr):
    t,th,p = system()
    sec = projectors(t.g,'gamma','A1',tr)
    x = p.occ[420:448]
    logs = image_logs(t.prepare(th),sec,x)
    valid = np.isfinite(coherent_logs(logs,sec))
    x,logs = x[valid],logs[valid]
    w = np.ones(len(x))/len(x)
    products = []
    for scratch in (None,tmp_path):
        el,z,j = evaluate(t,th,sec,x,logs,2.4,True,scratch=scratch)
        assert isinstance(z,np.memmap)==(scratch is not None)
        op,g,f = sr_system(t,sec,w,el,z,j,scratch=scratch)
        if tr:
            from fullpf_sr import RealTRDesign
            # The operator wraps the mapped complex buffer. Check the
            # actual storage and both signs in physical parameter order.
            assert isinstance(op,RealTRDesign)
            assert isinstance(op.x,np.memmap)==(scratch is not None)
            assert np.shares_memory(op.x,z)
            n = t.norb
            dense = np.column_stack((z[:,:n].real,-z[:,:n].imag,j.real,
                                     z[:,n:].real,-z[:,n:].imag))
            np.testing.assert_array_equal(op.columns(np.arange(t.nparam)),dense)
            np.testing.assert_allclose(op@g,dense@g,rtol=1.e-11,atol=1.e-11)
            np.testing.assert_allclose(g,dense.T@f,rtol=1.e-11,atol=1.e-11)
            for axis in (0,1):
                np.testing.assert_allclose(op.norms(axis),(dense**2).sum(axis=axis),atol=1.e-11)
            shift = .08
            ref = np.linalg.solve(dense@dense.T+shift*np.eye(len(f)),f)
            np.testing.assert_allclose(op.dual_solver(shift)(f),ref,rtol=1.e-10,atol=1.e-10)
        products.append((op@g,g,f))
    for a,b in zip(*products):
        np.testing.assert_allclose(a,b,atol=1.e-11)
    assert not list(tmp_path.iterdir())


def test_independent_probe_masks_with_recycled_workspace():
    """Untouched rows in the two quadratures must not leak stale values."""
    from fullpf_kernels import parameters, _energy, _energy_scratch
    from fullpf_projected import _workspace, _reduce
    t, th, p = system()
    s = parameters(t.prepare(th))
    x = p.occ[[78,145,225,311]].copy()
    ref, work = _workspace(t,len(x)), _workspace(t,len(x))
    args = (s,x,t.edge_i,t.edge_j,t.edge_t,2.4,False)
    actual = _energy_scratch(s,t.edge_i,t.edge_j)
    base = _energy(*args,ref)[0]
    assert ref[3].all()
    mask = np.array([[1,0],[0,1],[1,1],[0,0]],bool)
    for m in (mask, ~mask):
        for data in work[:3]:
            data.fill(np.nan)
        work[3].fill(False)
        energy = _energy(*args,work,m,actual)[0]
        np.testing.assert_allclose(energy,np.where(m[:,0],base,0.),rtol=1.e-13)
        np.testing.assert_array_equal(work[3],m[:,1])
        for a,b in zip(work[:3],ref[:3]):
            np.testing.assert_allclose(a[m[:,1]],b[m[:,1]],rtol=1.e-13)
            assert np.isnan(a[~m[:,1]]).all()
        w = m[:,1]*(.1+.3j)
        z = np.zeros(t.norb+t.nb,complex)
        j = np.zeros(t.nj,complex)
        bad = np.zeros(len(x),bool)
        _reduce(work,w,z,j,t.norb,bad)
        assert not bad.any()
        np.testing.assert_allclose(z,w@np.column_stack((ref[0],ref[2])),atol=1.e-13)
        np.testing.assert_allclose(j,w@ref[1],atol=1.e-13)

@pytest.mark.parametrize('width',[1,3,5,7])
def test_shared_pfaffian_products(width):
    """Complex bilinear contractions, including padding and repeated sites."""
    from fullpf_kernels import _matrix, _green, _row_data, _products
    rng = np.random.default_rng(790+width)
    ns = 37
    x = rng.choice(ns,16,replace=False)
    sites = rng.integers(ns,size=(ns,width))
    sites[:,0] = np.arange(ns)
    z = rng.normal(size=(ns,ns))+1j*rng.normal(size=(ns,ns))
    f = z-z.T
    w = .07*(rng.normal(size=sites.shape)+1j*rng.normal(size=sites.shape))
    if width==1:
        w.fill(0)
    else:
        sites[::3,-1] = sites[::3,0]
        w[::2,-1] = 0.
    s = (f,sites,w,len(x)/ns,np.zeros((ns,ns)),np.zeros(ns))
    r = _row_data(s,x)
    dense = np.zeros((len(x),ns),complex)
    np.add.at(dense,(np.arange(len(x))[:,None],sites[x]),r)
    pt = np.full_like(dense,np.nan)
    a = _matrix(s,x,r,pt)
    np.testing.assert_array_equal(a,_matrix(s,x,r))
    np.testing.assert_allclose(a,dense@f@dense.T,atol=1.e-12)
    np.testing.assert_allclose(pt,(f@dense.T).T,atol=1.e-12)
    inv = np.linalg.inv(a)
    gt,base = _green(s,x,r,inv)
    g,h = _products(s,x,r,inv,True,None,pt)
    np.testing.assert_allclose(pt,base,atol=1.e-12)
    np.testing.assert_allclose(g,gt,atol=1.e-12)
    np.testing.assert_allclose(h,f+gt.T@base,atol=1.e-12)


def test_projection_correction_boundaries():
    from fullpf_projected_sampler import correction_schedule
    edges,warm,stride = correction_schedule(7,5,3,4,3)
    assert (warm,stride)==(3,2)
    np.testing.assert_array_equal(np.diff(edges),np.array([3,3,1,3,2,3,2,3,2])*4)
    for burn in (0,1,2,7):
        for thin in (1,2,5):
            for span in (1,2,3,10):
                edges,warm,stride = correction_schedule(burn,thin,4,3,span)
                assert np.all((np.diff(edges)>0) & (np.diff(edges)<=3*span))
                np.testing.assert_array_equal(edges[warm::stride],3*(burn+thin*np.arange(5)))
    with pytest.raises(ValueError,match='positive integer'):
        correction_schedule(0,1,2,5,0)
    t,th,_ = system()
    sec = projectors(t.g,'K')
    with pytest.raises(ValueError,match='Direct MH'):
        ProjectedSampler(t,sec,12,4,direct=True,correction_span=2)
    def draw(span,threads):
        t.pf_threads = threads
        chain = ProjectedSampler(t,sec,4421,4,5,balanced_probability=.3,correction_span=span)
        return chain.draw(th,60,7,5)
    x,ll,info = draw(3,1)
    y,ly,info2 = draw(3,2)
    assert info==info2 and info['outer_steps']==4*(3+15*2)
    assert info['raw_hops']==4*5*(7+15*5)
    np.testing.assert_array_equal(x,y)
    np.testing.assert_array_equal(ll,ly)
    np.testing.assert_allclose(ll,image_logs(t.prepare(th),sec,x))


def test_vap_probe_schedule_restart(tmp_path):
    import csv,json
    from run_fullpf_vap import main
    src = tmp_path/'raw'
    src.mkdir()
    model = dict(geometry='ring3',L1=1,L2=1,nf=4,t=1.,t1=-.5,t2=.5,
                 filling='2/9',V=2.4,ansatz='pfaffian',backflow='bond',
                 jastrow_shells=4,trial_kind='fullpf_only')
    (src/'config.json').write_text(json.dumps(model))
    np.savez(src/'final_params.npz',theta=system()[1])
    def train(out,steps,*more,span=2,start=3):
        return main([str(src),'--output',str(out),'--steps',str(steps),'--samples','32',
                     '--chains','4','--burn','3','--eval-samples','64','--eval-burn','7',
                     '--thin','3','--point','A1','--probes','3','--full-from',str(start),
                     '--correction-span',str(span),'--skip-before',*more])
    out = tmp_path/'partial'
    train(out,2)
    resumed = train(out,4,'--resume')
    full = train(tmp_path/'whole',4)
    for key in ('final_parameter_sha256','E_per_site','sampler'):
        assert resumed[key]==full[key]
    with (out/'trace.csv').open() as fp:
        rows = list(csv.DictReader(fp))
    assert [r['probes'] for r in rows]==['3','3','0','0']
    assert [r['full_sum'] for r in rows]==['False','False','True','True']
    assert resumed['sampler']['outer_steps']==4*(4+16)
    assert resumed['energy_method']=='complete'
    paired = train(tmp_path/'screen',4,'--eval-probes','3')
    assert paired['final_parameter_sha256']==full['final_parameter_sha256']
    assert paired['sampler']==full['sampler']
    assert paired['energy_method']=='paired_probes' and paired['probe_error_per_site']>0
    assert 'variance_per_site' not in paired and 'noisy_energy_split_rhat' in paired
    with pytest.raises(ValueError,match='Cannot resume'):
        train(out,5,'--resume',span=1)
    with pytest.raises(ValueError,match='Cannot resume'):
        train(out,5,'--resume',start=4)


def test_screening_variance_and_repeated_rows():
    from run_fullpf_vap import validation_values
    t,th,p = system()
    sec = projectors(t.g,'gamma','A2')
    x = np.repeat(p.occ[[440]],64,axis=0)
    logs = image_logs(t.prepare(th),sec,x)
    values,diag = validation_values(t,th,sec,2.4,x,logs,16,4,912)
    assert diag['unique']==1 and values.real.std()>.01
    offsets = np.random.default_rng(912).random((len(x),2))
    pair = np.column_stack([evaluate(t,th,sec,x,logs,2.4,probes=4,offsets=off)[0]
                            for off in (offsets,offsets[:,::-1])])
    np.testing.assert_allclose(values,pair.mean(axis=1),atol=1.e-12)
    diff = (pair[:,0]-pair[:,1])/2
    np.testing.assert_allclose(diag['probe_error_per_site'],np.linalg.norm(diff.real)/(t.g.Ns*len(x)))
    np.testing.assert_allclose(diag['probe_variance_per_site'],np.mean(abs(diff)**2)/t.g.Ns)
    for budget in (0,len(sec.coeff)):
        exact,info = validation_values(t,th,sec,2.4,x,logs,16,budget,912)
        assert info['energy_method']=='complete' and info['probe_error_per_site']==0.
        np.testing.assert_array_equal(exact,np.repeat(exact[0],len(x)))

@pytest.mark.parametrize('balanced',[0.,.45])
def test_local_filter_dense_replay(balanced):
    """Replay the complete two-factor decision including rejected snapshots."""
    from fullpf_kernels import (_chain,parameters,proposals,balance_choices,
                                _empty_site,_balanced_site)
    t,th,p = system(4)
    prep = t.prepare(th)
    rng = np.random.default_rng(52104)
    steps = 1024
    slots,empty,gi,repl,logu = proposals(rng,1,steps,t.g.Ns,t.nf,.05)
    bal = balance_choices(rng,slots.shape,balanced,.05)[0]
    x = p.occ[17].copy()
    scratch = np.empty(t.g.Ns,bool)
    expected = []
    screened = 0
    for n in range(steps):
        s = slots[0,n]
        if gi[0,n]>=0:
            y = repl[gi[0,n]].copy()
        else:
            y = x.copy()
            if len(bal) and bal[n]>=0:
                y[s] = _balanced_site(x,x[s],scratch,bal[n])
            else:
                y[s] = _empty_site(x,scratch,empty[0,n])
        # Direct amplitudes in arbitrary particle order, independent of _move.
        roots = np.stack([x,y])
        dj = np.diff(prep.jastrow(roots))[0]
        dl = np.diff(prep.logabspsi(roots))[0]
        df = dl-dj
        forward = min(0.,2*dj)+min(0.,2*df)
        reverse = min(0.,-2*dj)+min(0.,-2*df)
        assert abs(forward-reverse-2*dl)<1.e-11
        if gi[0,n]<0 and logu[0,n]>=2*dj:
            screened += 1
        if logu[0,n]<forward:
            x = y
        expected.append(np.sort(x))
    assert screened>0
    for dense in (True,False):
        actual = _chain(parameters(prep),p.occ[17],slots[0],empty[0],gi[0],
                        repl,logu[0],1,0,1,steps,dense,bal,True,True)
        np.testing.assert_array_equal(actual[0],expected)
        assert actual[10]==screened


def test_span_benchmark_paired_controls():
    from benchmark_fullpf_vap import scan
    t,th,_ = system()
    t.pf_threads = 1
    t.local_filter = True
    t.global_filter = True
    sec = projectors(t.g,'gamma','A1')
    rows = list(scan(t,th,2.4,sec,4,32,5,3,4,442,0.1,[1,2],[0,3],.2))
    assert len(rows)==4
    for full,noise in zip(rows[::2],rows[1::2]):
        assert full['difference_from_full']==0.
        assert noise['energy_method']=='paired_probes'
        assert noise['difference_from_full']==noise['E_per_site']-full['E_per_site']
        assert full['raw_hops']==noise['raw_hops']==(4*5+32*3)*4
        assert full['local_screened']==noise['local_screened']>0
        assert full['sampling_s']==noise['sampling_s']
        assert 'ess_per_cpu_s' in full and 'ess_per_cpu_s' not in noise
    assert rows[0]['outer_steps']==116 and rows[2]['outer_steps']==76

def test_pivot_prefilter_extremes_and_near_ties():
    from fullpf_kernels import _logpf_upper
    rng = np.random.default_rng(4145)
    for scale in (1.e-215,1.e-155,1.e-122,1.,1.e124,1.e153,1.e202):
        for _ in range(6):
            a,b,c,d,e,f = rng.normal(size=6)+1j*rng.normal(size=6)
            b = a*1j*(1+np.finfo(float).eps)
            c *= .1
            mat = np.array([[0,a,b,c],[-a,0,d,e],[-b,-d,0,f],[-c,-e,-f,0]])
            got = _logpf_upper(scale*mat)
            ref = np.log(a*f-b*e+c*d)+2*np.log(scale)
            assert abs(np.exp(got-ref)-1)<1.e-12
        # Force two very different magnitudes in one pivot row.
        u,v = (1.e-210,1.e195) if scale<1 else (1.e195,1.e-210)
        a = np.zeros((4,4),complex)
        a[0,1],a[2,3],a[0,2],a[1,3] = u,1.,1j*v,1.
        assert abs(np.exp(_logpf_upper(a)-np.log(u-1j*v))-1)<1.e-12

def test_reuse_projected_line_search_endpoints(monkeypatch):
    import fullpf_projected_sampler as walkers
    t,th,_ = system()
    sec = projectors(t.g,'K')
    a = ProjectedSampler(t,sec,790,4,balanced_probability=.25,correction_span=2)
    b = ProjectedSampler(t,sec,790,4,balanced_probability=.25,correction_span=2)
    x,ll,_ = a.draw(th,36,5,3)
    b.draw(th,36,5,3)
    pool = ProjectedPool(sec,x,ll)
    updated = th*.984
    logs,_,_ = pool.reweight(t.prepare(updated))
    a.retain_endpoints(updated,pool,logs)
    calls = []
    def count(*args):
        calls.append(len(args[-1]))
        return image_logs(*args)
    monkeypatch.setattr(walkers,'image_logs',count)
    first = a.draw(updated,20,3,2)
    assert not calls
    second = b.draw(updated,20,3,2)
    assert calls==[4]
    for left,right in zip(first,second):
        np.testing.assert_equal(left,right)
    pool = ProjectedPool(sec,first[0],first[1])
    a.retain_endpoints(updated,pool,pool.logs)
    updated[1] += .01
    a.draw(updated,12,1,1)
    assert calls==[4,4]
    with pytest.raises(ValueError,match='endpoints'):
        a.retain_endpoints(updated,pool,pool.logs[:0])


def test_resume_reuses_only_intact_completed_vap(tmp_path,monkeypatch):
    import json
    import run_fullpf_vap as vap
    src = tmp_path/'raw'
    src.mkdir()
    model = dict(geometry='ring3',L1=1,L2=1,nf=4,t=1.,t1=-.5,t2=.5,
                 filling='2/9',V=2.4,ansatz='pfaffian',backflow='bond',
                 jastrow_shells=4,trial_kind='fullpf_only')
    (src/'config.json').write_text(json.dumps(model))
    np.savez(src/'final_params.npz',theta=system()[1])
    out = tmp_path/'fit'
    def fit(n,*extra):
        return vap.main([str(src),'--output',str(out),'--steps',str(n),'--samples','16',
                         '--chains','4','--eval-samples','16','--eval-burn','4',*extra])
    fit(1,'--skip-before')
    calls = []
    original = vap.energy_report
    def record(*args,**kwargs):
        calls.append(args[-1])
        return original(*args,**kwargs)
    monkeypatch.setattr(vap,'energy_report',record)
    reuse = ('--resume','--reuse-complete')
    fit(1,*reuse,'--skip-before')
    assert calls==[]
    fit(1,*reuse)
    assert calls==[1,2]
    calls.clear()
    cached = fit(1,*reuse)
    assert calls==[] and cached['before'] is not None
    fit(1,'--resume')
    assert calls==[2]
    for name in ('summary.json','validation_record.json','final_params.npz','config.json'):
        calls.clear()
        (out/name).write_bytes(b'broken')
        assert fit(1,*reuse)['E_per_site']==cached['E_per_site']
        assert calls==[2]
    calls.clear()
    with pytest.raises(ValueError,match='Cannot resume'):
        fit(1,*reuse,'--seed','987321')
    assert calls==[]
    assert fit(2,*reuse)['steps_completed']==2
    assert calls==[2]
    calls.clear()
    original_hashes = vap.runner.source_hashes
    monkeypatch.setattr(vap.runner,'source_hashes',lambda cfg:dict(original_hashes(cfg),changed='yes'))
    fit(2,*reuse)
    assert calls==[2]
