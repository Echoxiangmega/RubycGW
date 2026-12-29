"""Cross-check shared exact-sector kernels against separate evaluations."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial
from geometry import make_ring3_supercell, POINT_CENTER
from fullpf_symmetry import projectors, translations
from fullpf_projected_sampler import image_logs, coherent_logs
from fullpf_projected import evaluate, image_energy_logs, ProjectedPool
from fullpf_kernels import parameters
from fullpf_projected_order import ProjectedObservables
from fullpf_projected_correlations import _corr_kernel, _chain_correlations, plans, OrderAccumulator
from fullpf_order import JointOrder


def _data(nf,backflow=True):
    rng = np.random.default_rng(161)
    g = make_ring3_supercell(1 if nf<18 else 2,1 if nf<18 else 2,1.,-.5,.5)
    t = FullSpaceTrial(g,nf,backflow=backflow,kernel_backend='numba')
    theta = rng.normal(size=t.nparam)*.13
    # Preserve arbitrary particle ordering and multiple occurrences.
    x = np.asarray([rng.choice(g.Ns,nf,replace=False) for i in range(8)])
    x[4] = x[0]
    return t,theta,x


@pytest.mark.parametrize('l1,l2', [(1,1),(2,2),(2,4)])
def test_site_map_matches_scalar(l1,l2):
    g = make_ring3_supercell(l1,l2,1.,-.5,.5)
    def scalar(matrix):
        p = []
        for r in g.positions:
            q = POINT_CENTER + matrix@(r-POINT_CENTER)
            indices = []
            for i,target in enumerate(g.positions):
                d = np.linalg.solve(g.B,q-target)
                if np.max(abs(d-np.rint(d)))<1e-8:
                    indices.append(i)
            if len(indices)!=1:
                return None
            p.extend(indices)
        return np.asarray(p) if len(set(p))==g.Ns else None
    for matrix in (g._rotation(120),g._mirror(0),g._rotation(41)):
        expected = scalar(matrix)
        actual = g.site_map(matrix)
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual,expected)


def test_cached_group_uses_actual_bonds():
    g = make_ring3_supercell(1,1,1.,-.5,.5)
    shifts = translations(g)
    assert shifts is translations(g) and not shifts.flags.writeable
    np.testing.assert_array_equal(shifts,[g.translate(x) for x in g.reps])
    projectors(g,'gamma','lg_A1')
    g.t['t1'] = g.t['t2']
    fresh = make_ring3_supercell(1,1,1.,.5,.5)
    np.testing.assert_array_equal(projectors(g,'gamma','lg_A1').forward,
                                  projectors(fresh,'gamma','lg_A1').forward)
    g.edges = g.edges[1:]
    with pytest.raises(ValueError,match='Hamiltonian'):
        projectors(g,'gamma','none')


@pytest.mark.parametrize('nf,backflow,tr',[(4,False,False),(4,True,True),
                                           (40,True,False),(44,False,True),(48,True,True)])
def test_fused_signed_image_energies(nf,backflow,tr):
    t,theta,x = _data(nf,backflow)
    sec = projectors(t.g,'gamma','none',tr,.29 if tr else 0.)
    prep = t.prepare(theta)
    logs = image_logs(prep,sec,x)
    signed,local = image_energy_logs(prep,sec,x,3.,5)
    np.testing.assert_allclose(signed,logs,rtol=1e-13,atol=1e-12)
    ref = evaluate(t,theta,sec,x,logs,3.,batch=5)[0]
    actual = evaluate(t,theta,sec,x,signed,3.,batch=5,image_energy=local)[0]
    np.testing.assert_allclose(actual,ref,rtol=1e-12,atol=1e-11)
    pool = ProjectedPool(sec,x,logs)
    candidate = t.prepare(theta*.992)
    cached,_ = image_energy_logs(candidate,sec,pool.occ,3.,3)
    for a,b in zip(pool.reweight(candidate),pool.reweight(candidate,cached)):
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-12)
    with pytest.raises(ValueError):
        evaluate(t,theta,sec,x,signed,3.,grad=True,image_energy=local)


@pytest.mark.parametrize('momentum,point,tr,node',[
    ('K','c3+',False,False),('gamma','A1',True,False),('gamma','none',False,True)])
def test_joint_order_against_separate(momentum,point,tr,node):
    t,theta,x = _data(2 if node else 4)
    if node:
        f = np.zeros((t.g.Ns,t.g.Ns),complex)
        f[0,1] = 1.
        theta = t.pack(f-f.T,np.zeros(t.nj),np.zeros(t.nb,complex))
        x[:] = [0,1]
    sec = projectors(t.g,momentum,point,tr,.45 if tr else 0.)
    prep = t.prepare(theta)
    s = parameters(prep)
    logs = image_logs(prep,sec,x)
    if node:
        assert np.any(~np.isfinite(logs.real))
    assert np.all(np.isfinite(coherent_logs(logs,sec)))
    chains = 4
    joint = JointOrder(t,x,chains,2,781,'ab')
    shared = JointOrder(t,x,chains,2,781,'ab')
    separate = ProjectedObservables(sec,logs,chains,209)
    acc = OrderAccumulator(t,np.ones(len(x))/len(x))
    sites,op,anchors,_ = plans(t,acc,True)
    edges = np.asarray([(e.i,e.j) for e in t.g.edges],np.int64)
    expected = []
    for i in range(chains):
        rows = x[i::chains].copy()
        ids,bonds,dr,spatial,pair,rho = joint.buffers(i)
        ref = np.zeros_like(spatial)
        expected.append(separate.accumulate(i,prep.jconstant,s,rows,ids,bonds,dr,ref,None))
        args = (s,rows,logs[i::chains].copy(),sec.inverse,sec.coeff,sec.real,
                prep.jconstant,sites,op,anchors,edges,np.ones(len(rows))/len(rows),
                0,np.zeros(len(rows)))
        before = _corr_kernel(*args)
        after = _corr_kernel(*args,(ids,bonds,dr,spatial,pair,rho))
        grouped = _chain_correlations(s,rows,args[2],sec,prep.jconstant,sites,op,
                                      anchors,edges,0,args[-1],shared.buffers(i))
        for a,b in zip(before,grouped):
            np.testing.assert_allclose(a,b,atol=1e-12)
        for a,b in zip(before,after):
            np.testing.assert_allclose(a,b,atol=1e-12)
        np.testing.assert_allclose(spatial,ref,atol=1e-12)
    joint.finish()
    shared.finish()
    np.testing.assert_allclose(shared.pair,joint.pair,atol=1e-12)
    np.testing.assert_allclose(shared.rho,joint.rho,atol=1e-12)
    np.testing.assert_allclose(shared.inputs[-1],joint.inputs[-1],atol=1e-12)
    for actual,reference in zip((joint.pair,joint.rho),zip(*expected)):
        np.testing.assert_allclose(actual,np.stack(reference),atol=1e-12)
    with pytest.raises(ValueError):
        joint.finish()


@pytest.mark.parametrize('momentum,point,tr',[('K','c3+',False),('gamma','lg_E1',True)])
def test_diagnostics_share_signed_permutations(monkeypatch,momentum,point,tr):
    import fullpf_quantum_numbers as qn
    t,theta,x = _data(4)
    sec = projectors(t.g,momentum,point,tr,.6 if tr else 0.)
    prep = t.prepare(theta)
    logs = image_logs(prep,sec,x)
    count = []
    def record(*args):
        count.append(1)
        return image_logs(*args)
    monkeypatch.setattr(qn,'image_logs',record)
    checks = qn.diagnose(t,theta,sec,x,logs,4)['unitary_checks']
    assert len(count)<len(checks)
    r = t.g.symmetry(t.g._rotation(120))
    permutations = [t.g.translate(dr) for dr in np.eye(2,dtype=int)]+[r,r[r]]
    base = coherent_logs(logs,sec)
    for key,p in zip(['T1','T2','C3','C3_squared'],permutations):
        values = image_logs(prep,sec,np.argsort(p)[x])
        ref = np.mean(np.exp(coherent_logs(values,sec)-base))
        row = checks[key]
        np.testing.assert_allclose(row['overlap_real']+1j*row['overlap_imag'],ref,atol=1e-12)


@pytest.mark.parametrize('nf,backflow,tr',[(44,True,False),(48,False,True)])
def test_anchor_contractions_match_full(nf,backflow,tr):
    rng = np.random.default_rng(727)
    g = make_ring3_supercell(2,4,1.,-.5,.5)
    t = FullSpaceTrial(g,nf,backflow=backflow,kernel_backend='numba')
    theta = rng.normal(size=t.nparam)*.04
    x = np.array([rng.choice(g.Ns,nf,replace=False) for i in range(8)])
    sec = projectors(g,'gamma','lg_A1',tr,.65 if tr else .0)
    prep = t.prepare(theta)
    logs = image_logs(prep,sec,x)
    s = parameters(prep)
    acc = OrderAccumulator(t,np.ones(len(x))/len(x))
    sites,op,anchors,_ = plans(t,acc,True)
    edges = np.asarray([(e.i,e.j) for e in g.edges],np.int64)
    order = JointOrder(t,x,4,1,781,'ab')
    assert len(anchors)==2
    for i in range(4):
        args = (s,x[i::4].copy(),logs[i::4].copy(),sec.inverse,sec.coeff,sec.real,
                prep.jconstant,sites,op,anchors,edges,np.full(2,.5),0,np.zeros(2))
        sparse = _corr_kernel(*args)
        # A joint pair measurement requires H on the full site space.
        full = _corr_kernel(*args,order.buffers(i))
        for actual,ref in zip(sparse,full):
            np.testing.assert_allclose(actual,ref,atol=2e-10,rtol=1e-10)


def test_screen_cache_rejects_changed_hamiltonian_and_sampler(monkeypatch,tmp_path):
    import json
    import run_fullpf_sector_search as run
    opts = dict(chains=4,micro=10,eval_burn=4,eval_thin=2,raw_burn=5,
                correction_span=1,global_probability=.01,balanced_probability=.1,threads=1)
    cfg = dict(V=4.,t=1.,t1=-.5,t2=.5,seed='normal',global_filter=False)
    monkeypatch.setattr(run.staged,'complete_raw',lambda d:(cfg,{},'sha'))
    monkeypatch.setattr(run.vap,'read_start',lambda d,n:(None,None,cfg,'sha'))
    monkeypatch.setattr(run,'overlap_screen',lambda *args:dict(sectors=[dict(weight=1.)]))
    def read():
        return run.screen_raw(tmp_path,tmp_path,opts,[],16)
    cached = read()
    assert read()==cached
    for d,key,value in ((cfg,'V',3.),(cfg,'t1',.5),(cfg,'global_filter',True),
                        (opts,'correction_span',3)):
        saved = d[key]
        d[key] = value
        with pytest.raises(ValueError,match='Screen settings changed'):
            read()
        d[key] = saved
    # v2 reports from before the context field remain resumable.
    del cached['context']
    (tmp_path/'raw_sector_screen.json').write_text(json.dumps(cached))
    assert read()==cached

@pytest.mark.parametrize('filters',[False,True])
def test_segment_reuse_permutation_and_rebuilds(filters):
    from fullpf_kernels import (_chain_segment,_matrix,_row_data,_jastrow,_root_logpf,
                                proposals,balance_choices)
    t,theta,x = _data(44)
    s = parameters(t.prepare(theta))
    rng = np.random.default_rng(883)
    endpoint = x[0]
    previous = None
    skipped = 0
    for _ in range(31):
        # Consecutive accepted endpoints have the same occupied set but
        # image pullbacks may change every particle's position in the list.
        start = rng.permutation(endpoint)
        slots,empty,gid,repl,u = proposals(rng,1,17,t.g.Ns,t.nf,.03)
        bal = balance_choices(rng,slots.shape,.35,.03)
        args = (s,start,slots[0],empty[0],gid[0],repl,u[0],17,0,1,1,
                False,bal[0],filters,filters)
        plain,_ = _chain_segment(*args)
        actual,previous = _chain_segment(*args,previous)
        skipped += int(actual[5]==0)
        np.testing.assert_array_equal(plain[1],actual[1])
        assert plain[2:5]==actual[2:5] and plain[6:]==actual[6:]
        endpoint,mat,inv,since,safe,lp = previous
        assert 0<=since<32 and safe
        fresh = _matrix(s,endpoint,_row_data(s,endpoint))
        np.testing.assert_allclose(mat,fresh,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(fresh@inv,np.eye(t.nf),atol=1e-9)
        assert abs(lp-(_root_logpf(fresh).real+_jastrow(s,endpoint)))<1e-10
    assert skipped>0
    wrong = endpoint.copy()
    wrong[0] = np.setdiff1d(np.arange(t.g.Ns),endpoint)[0]
    with pytest.raises(ValueError,match='endpoint'):
        _chain_segment(s,wrong,*args[2:],previous)


@pytest.mark.parametrize('tr',[False,True])
def test_fold_periodic_gradient_after_image_sum(tr):
    from run_unrestricted_vmc import geometry,make_trial
    from fullpf_periodic_projection import periodic_trial,lift,quotient
    cfg = dict(geometry='fullpf72',L1=2,L2=1,t=1.,t1=-.5,t2=.5,nf=44,
               filling='11/36',V=4.,ansatz='pfaffian',backflow='bond',jastrow_shells=4,
               trial_kind='fullpf_only',pf_engine='fused',kernel_backend='numba',
               pf_threads=1,random_kind='mixed',seed='normal')
    g,nf = geometry(cfg)
    t = make_trial(g,nf,cfg)
    p = periodic_trial(t,cfg)
    rng = np.random.default_rng(927)
    theta = lift(t,p,rng.normal(size=p.nparam)*.03)
    x = np.array([np.sort(rng.choice(g.Ns,nf,replace=False)) for _ in range(3)])
    sec = quotient(p,projectors(g,'0,1/2','lg_A1',tr,.23 if tr else 0.))
    logs = image_logs(t.prepare(theta),sec,x)
    args = t,theta,sec,x,logs,4.
    ref = evaluate(*args,grad=True,batch=7)
    # The lower budget permits one periodic row, but not two full rows.
    mib = (len(x)+1)*(p.norb+t.nb+t.nj)*16/2**20
    compact = evaluate(*args,grad=True,batch=7,restriction=p,max_mib=mib+.01)
    folded = evaluate(*args,grad=True,batch=7,restriction=p,max_mib=32.)
    for a,b in zip(compact,folded):
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(ref[0],folded[0],atol=1e-11)
    np.testing.assert_allclose(ref[2],folded[2],atol=1e-11)
    np.testing.assert_allclose(folded[1][:,:p.norb],ref[1][:,:t.norb]@p.expand,atol=1e-10)
    np.testing.assert_allclose(folded[1][:,p.norb:],ref[1][:,t.norb:],atol=1e-10)
    with pytest.raises(MemoryError):
        evaluate(*args,grad=True,batch=7,restriction=p,max_mib=mib-.01)


def test_frozen_plan_rejects_stale_screen_before_writing_coverage(tmp_path,monkeypatch):
    import json
    import run_fullpf_sector_search as run
    cfg = dict(V=4.,seed='normal',t1=-.5)
    model = run.screen_model(cfg)
    monkeypatch.setattr(run.staged,'complete_raw',lambda d:(cfg,{},'sha'))
    rows = [dict(id='s000',q=[0.,0.],point='none',momentum='0,0')]
    entries = []
    for tag in ['a','b']:
        root = tmp_path/tag/'sector_search'
        root.mkdir(parents=True)
        entry = dict(raw=str(root.parent/'raw'),V=4.,seed='normal',raw_sha='sha',sectors=rows)
        entries.append(entry)
        screen = dict(identity=dict(raw_sha='sha',rows=rows),estimator=run.ESTIMATOR_VERSION,
                      context=dict(model=model),seed='normal',V=4.,
                      sectors=[dict(rows[0],weight=1.,pav_E_per_site=-.2,pav_E_per_site_error=.01)])
        (root/'raw_sector_screen.json').write_text(json.dumps(screen))
    plan = tmp_path/'plan.json'
    out = tmp_path/'short.json'
    plan.write_text(json.dumps(dict(entries=entries)))
    first = tmp_path/'a'/'sector_search'/'sector_coverage.json'
    second = tmp_path/'b'/'sector_search'/'raw_sector_screen.json'
    first.write_text('original')
    second.write_text(json.dumps(dict(screen,V=3.)))
    with pytest.raises(ValueError,match='disagree'):
        run.build_shortlist_plan(plan,out,2)
    assert not out.exists() and first.read_text()=='original'
    second.write_text(json.dumps(screen))
    assert run.build_shortlist_plan(plan,out,2)==2
    frozen = json.loads(out.read_text())['entries'][0]
    assert frozen['model']==model
    first.write_text('unchanged')
    with pytest.raises(ValueError,match='already exists'):
        run.build_shortlist_plan(plan,out,2)
    assert first.read_text()=='unchanged'
    cfg['t1'] = .5
    with pytest.raises(ValueError,match='model changed'):
        run.checked_raw(frozen)


@pytest.mark.parametrize('matrix', [
    [[1, 1], [-1, 2]], [[6, 0], [0, 6]], [[4, 4], [-4, 8]],
    [[-3, 5], [0, 7]], [[0, 4], [6, 0]], [[2, 7], [-3, 1]]
])
def test_finite_torus_momentum_grid(matrix):
    """Check negative determinant, cyclic and noncyclic translation groups."""
    from geometry import RubyPBC, _quotient_reps
    g = RubyPBC.__new__(RubyPBC)
    g.M = np.asarray(matrix, int)
    q = np.asarray(g.permitted_momenta())
    reps = np.asarray(_quotient_reps(matrix))
    assert q.shape == reps.shape and np.all((q >= 0) & (q < 1))
    assert list(map(tuple, q)) == sorted(set(map(tuple, q)))
    np.testing.assert_allclose(q @ g.M, np.rint(q @ g.M), rtol=0, atol=1e-13)
    u = np.exp(2j*np.pi*(q @ reps.T))/np.sqrt(len(q))
    np.testing.assert_allclose(u.conj().T @ u, np.eye(len(q)), rtol=0, atol=1e-13)
