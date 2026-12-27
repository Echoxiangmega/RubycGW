"""Independent dense and finite-difference checks of the fullpf fast path."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('numba')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial, primitive_geometry, mc_evaluation, logpf_batch
from fullpf_joint import JointDerivatives
from fullpf_kernels import parameters, _matrix, _inverse, _row_data, _move, _commit_move


def trial_data(bf, seed=2107):
    rng = np.random.default_rng(seed)
    t = FullSpaceTrial(primitive_geometry(2,2),8,backflow=bf!='off',kernel_backend='numba')
    t.fused_pf, t.pf_threads = True, 2
    theta = rng.normal(size=t.nparam)*.12
    if bf == 'zero':
        theta[-2*t.nb:] = 0.
    if bf == 'pure':
        theta[-2*t.nb:] = 0.
        theta[-1] = .03
    x = np.stack([np.sort(rng.choice(t.g.Ns,t.nf,replace=False)) for _ in range(26)])
    return t,theta,x


@pytest.mark.parametrize('packed',[False,True])
@pytest.mark.parametrize('bf',['off','zero','pure','complex'])
def test_joint_derivatives_and_coordinate_differences(packed,bf):
    t,theta,x = trial_data(bf)
    joint = JointDerivatives(t,theta,x,4,100,packed)
    ev = mc_evaluation(t,theta,x,3.7,4,chains=2,joint=joint)
    g,d,info = joint.finish(ev)
    assert info['joint_derivatives'] and info['joint_derivative_fallbacks']==0
    assert not hasattr(joint,'op')
    ref = t.dense_logderivatives(x,theta)
    eps = 1.e-6
    vector = np.random.default_rng(928).normal(size=t.nparam)
    diff = (np.exp(t.logpsi(x,theta+eps*vector)-ev.logs)
            -np.exp(t.logpsi(x,theta-eps*vector)-ev.logs))/(2*eps)
    np.testing.assert_allclose(ref@vector,diff,atol=2.e-7,rtol=1.e-7)
    ref -= ref.mean(axis=0)
    ref /= np.sqrt(len(x))
    force = 2*(ev.local-ev.local.mean())/np.sqrt(len(x))
    np.testing.assert_allclose(d.columns(np.arange(t.nparam)),np.vstack([ref.real,ref.imag]),
                               atol=3.e-12,rtol=3.e-11)
    np.testing.assert_allclose(g,(ref.conj().T@force).real,atol=3.e-11,rtol=3.e-11)


@pytest.mark.parametrize('bf',['off','zero','pure','complex'])
def test_three_column_updates_match_independent_dense_wavefunctions(bf):
    t,theta,xs = trial_data(bf)
    s = parameters(t.prepare(theta))
    rng = np.random.default_rng(463)
    ranks = set()
    for x0 in xs[:8]:
        x = x0.copy()
        r = _row_data(s,x)
        a = _matrix(s,x,r)
        inv,ok = _inverse(a)
        assert ok
        for i in range(11):
            slot = rng.integers(t.nf)
            y = x.copy()
            y[slot] = rng.choice(np.setdiff1d(np.arange(t.g.Ns),x))
            ry = _row_data(s,y)
            ratio,ids,vals,counts,d,small,wt = _move(s,x,r,a,inv,y,ry,slot)
            ranks.add(len(d))
            assert len(d)<=3
            pair = t._parts(np.stack([x,y]),theta)[1]
            logs = logpf_batch(pair)
            np.testing.assert_allclose(ratio,np.exp(logs[1]-logs[0]),rtol=1.e-9,atol=1.e-9)
            ok = _commit_move(a,inv,ids,vals,counts,d,small,wt,True)
            assert ok
            np.testing.assert_allclose(a,pair[1],rtol=2.e-12,atol=2.e-12)
            np.testing.assert_allclose(inv,np.linalg.inv(pair[1]),rtol=2.e-8,atol=2.e-8)
            x,r = y,ry
    if bf in ('off','zero'):
        assert ranks=={1}
    if bf=='complex':
        assert 3 in ranks and 2 in ranks


def test_joint_wrong_pool_and_memory_limit():
    t,theta,x = trial_data('complex')
    with pytest.raises(MemoryError):
        JointDerivatives(t,theta,x,4,1.e-6,False)
    op = JointDerivatives(t,theta,x,4,100,True)
    with pytest.raises(ValueError,match='original unweighted'):
        mc_evaluation(t,theta+.03,x,2.,4,chains=2,joint=op)
    ev = mc_evaluation(t,theta,x,2.,4,chains=2,joint=op)
    ev.weights[0] += 1.e-6
    with pytest.raises(ValueError,match='original uniform'):
        op.finish(ev)

def test_balanced_detailed_balance_every_configuration():
    """Enumerate every forward and reverse move on three triangles."""
    from itertools import combinations
    from fullpf_kernels import _balanced_site
    ns = 9
    scratch = np.empty(ns,bool)
    seen = [0,0,0]
    for n in range(1,ns):
        for x in combinations(range(ns),n):
            occ = np.array(x)
            counts = np.bincount(occ//3,minlength=3)
            for src in x:
                cand = [j for j in range(ns) if j not in x and
                        (j//3 == src//3 or counts[j//3] == counts[src//3]-1)]
                if not cand:
                    assert _balanced_site(occ,src,scratch,.4) == src
                    seen[2] += 1
                for k,dst in enumerate(cand):
                    assert _balanced_site(occ,src,scratch,(k+.5)/len(cand)) == dst
                    y = list(x)
                    y[y.index(src)] = dst
                    new = np.bincount(np.array(y)//3,minlength=3)
                    np.testing.assert_array_equal(np.sort(new),np.sort(counts))
                    back = [j for j in range(ns) if j not in y and
                            (j//3 == dst//3 or new[j//3] == new[dst//3]-1)]
                    assert len(cand)==len(back) and src in back
                    seen[int(src//3==dst//3)] += 1
    assert min(seen)>0


@pytest.mark.parametrize('bf',['off','complex'])
def test_balanced_sampler_replay_and_stats(bf):
    from unrestricted_ansatz import Metropolis
    from fullpf_kernels import draw, balance_choices
    t,theta,_ = trial_data(bf)
    t.global_probability = .07
    t.balanced_probability = .65
    results = []
    for dense,threads in [(False,1),(False,2),(True,1)]:
        t.pf_threads=threads
        m = Metropolis(t,theta,4117,6,10)
        x,acc = draw(m,theta,192,8,2,dense=dense)
        stats = m.last_kernel_stats
        assert 0 < stats['balanced_accepted'] < stats['balanced_attempted']
        assert stats['uniform_accepted'] > 0
        total = sum(stats[k+'_accepted'] for k in ('balanced','uniform','global'))
        assert total/(6*10*(8+32*2)) == acc
        results.append((x,acc,m.occ))
    for z in results[1:]:
        for actual,expected in zip(z,results[0]):
            np.testing.assert_array_equal(actual,expected)
    rng = np.random.default_rng(724)
    state = rng.bit_generator.state
    balance_choices(rng,(32,16),0.,.05)
    assert rng.bit_generator.state == state
    with pytest.raises(ValueError):
        balance_choices(rng,(3,6),.95,.05)

def test_signed_root_logs_with_unordered_slots_and_separated_scales():
    from fullpf_kernels import root_logs,_root_logpf
    rng = np.random.default_rng(374)
    for bf in ('off','zero','complex'):
        t,theta,x = trial_data(bf)
        x[::2] = x[::2,::-1]
        logs = root_logs(t.prepare(theta),x,7)
        np.testing.assert_allclose(np.exp(logs-t.logpsi(x,theta)),1.,atol=1.e-11,rtol=1.e-11)
    for n in (2,8,24,66,88):
        a = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        for scale in (1.e-60,1.,1.e60):
            z = (a-a.T)*scale
            computed = _root_logpf(z)
            expected = logpf_batch(z[None,:,:])[0]
            assert abs(np.exp(computed-expected)-1.)<1.e-9
    assert np.isneginf(_root_logpf(np.zeros((6,6),complex)).real)


def test_fused_only_and_positive_uniform_weight():
    from run_unrestricted_vmc import make_trial
    g=primitive_geometry(2,2)
    a = dict(trial_kind='fullpf_only',geometry='primitive',ansatz='pfaffian',pf_engine='legacy',
             backflow='bond',jastrow_shells=4,balanced_probability=.3,global_probability=.05)
    with pytest.raises(ValueError,match='Balanced hops'):
        make_trial(g,8,a)
    a.update(pf_engine='fused')
    for b in (np.nan,-.001,.95,1.):
        with pytest.raises(ValueError,match='balanced-probability'):
            make_trial(g,8,dict(a,balanced_probability=b))

@pytest.mark.parametrize('bf',['off','zero','pure','complex'])
def test_sparse_transitions_sign_contacts_and_interaction(bf):
    from fullpf_kernels import _products,_jastrow
    from fullpf_transitions import (transition_minor,incoming,workspace,
                                    jastrow_field,jastrow_change)
    t,theta,xs = trial_data(bf)
    p = t.prepare(theta)
    s = parameters(p)
    reverse = incoming(s)
    scratch = workspace(s,reverse)
    for x in xs[:6]:
        x = x[::-1].copy()
        r = _row_data(s,x)
        inv,ok = _inverse(_matrix(s,x,r))
        assert ok
        gt,h = _products(s,x,r,inv,True)
        index = np.full(t.g.Ns,-1,dtype=np.int64)
        index[x] = np.arange(len(x))
        field = jastrow_field(s,x)
        empty = np.flatnonzero(index<0)
        target,values = [],[]
        for q in range(7):
            i,j = x[q:q+2]
            k,l = empty[q:q+2]
            for src,dst,u,v in [(i,k,-1,-1),(i,i,j,k),(i,j,j,k),(i,k,j,i),
                                (i,k,j,j),(i,i,j,j),(i,j,j,i),(i,k,j,l),(i,l,j,k)]:
                y = x.copy()
                y[index[src]] = dst
                if u>=0:
                    y[index[u]] = v
                z = transition_minor(s,reverse,scratch,index,r,inv,gt,h,src,dst,u,v)
                dj = jastrow_change(s[4],field,src,dst,u,v)
                np.testing.assert_allclose(dj,_jastrow(s,y)-_jastrow(s,x),atol=1.e-13)
                target.append(y)
                values.append(z*np.exp(dj))
        ref = t.logpsi(np.stack(target),theta)
        np.testing.assert_allclose(values,np.exp(ref-t.logpsi(x[None,:],theta)[0]),
                                   rtol=2.e-10,atol=2.e-10)


def test_small_pfaffian_upper_triangle_with_pivoting():
    from fullpf_transitions import _pf_inplace
    rng = np.random.default_rng(84710)
    for n in range(2,13,2):
        a = rng.normal(size=(100,n,n))+1j*rng.normal(size=(100,n,n))
        a -= a.transpose(0,2,1).copy()
        # The scratch buffer is reused with different active ranks.
        buf = np.full((12,12),np.nan+1j*np.nan)
        upper = np.triu_indices(n,1)
        for x,log in zip(a,logpf_batch(a)):
            buf[upper] = x[upper]
            np.testing.assert_allclose(_pf_inplace(buf,n),np.exp(log),rtol=1.e-11,atol=1.e-10)

@pytest.mark.parametrize('bf',['off','zero','pure','complex'])
@pytest.mark.parametrize('mapped',[False,True])
def test_inverse_factors_recover_entire_sr_operator(bf,mapped,tmp_path):
    from fullpf_sr import compact_gradient
    from unrestricted_ansatz import sr_direction
    from unrestricted_sr import diagonal_scaled_direction
    t,theta,x = trial_data(bf)
    x[1::2] = x[1::2,::-1]
    scratch = tmp_path if mapped else None
    op = JointDerivatives(t,theta,x,4,100,True,scratch,'inverse')
    ev = mc_evaluation(t,theta,x,3.7,4,chains=2,joint=op)
    g,d,info = op.finish(ev)
    grad,ref,_ = compact_gradient(t,theta,ev,4,100)
    assert d.finite() and info['jacobian_storage'].startswith('inverse')
    assert d.factors.shape == (len(x),t.nf*(t.nf-1)//2)
    rng=np.random.default_rng(744)
    ids=np.r_[0,t.norb-1,2*t.norb-1,2*t.norb,t.nparam-1,rng.integers(t.nparam,size=85)]
    scale=1.+np.sqrt(ref.norms(0))
    d /= scale
    ref /= scale
    for axis,actual in enumerate(d.preconditioner_norms()):
        np.testing.assert_allclose(actual,ref.norms(axis),rtol=2.e-11,atol=2.e-11)
    np.testing.assert_allclose(d.columns(ids),ref.columns(ids),atol=1.e-11,rtol=1.e-10)
    d *= scale
    ref *= scale
    np.testing.assert_allclose(g,grad,atol=1.e-11,rtol=1.e-10)
    ids = np.arange(t.nparam)
    np.testing.assert_allclose(d.columns(ids),ref.columns(ids),atol=1.e-11,rtol=1.e-10)
    v = np.random.default_rng(623).normal(size=t.nparam)
    np.testing.assert_allclose(d@v,ref@v,atol=1.e-10)
    np.testing.assert_allclose(d.T@(d@v),ref.T@(ref@v),atol=1.e-10)
    for a in (0,1):
        np.testing.assert_allclose(d.norms(a),ref.norms(a),atol=1.e-11)
    f = 2*np.sqrt(ev.weights)*(ev.local-ev.weights@ev.local)
    force = np.r_[f.real,f.imag]
    for method in (sr_direction,diagonal_scaled_direction):
        exact,_ = method(ref,grad,.1,solver='woodbury',sample_force=force,tol=1.e-8)
        step,check = method(d,g,.1,solver='auto',sample_force=force,preconditioner='sample-lowrank',
                            precondition_rank=12,tol=1.e-8)
        assert check['sr_regularization_retries']==0
        residual = check['cg_relative_residual']
        assert residual < 1.01e-8
        np.testing.assert_allclose(step,exact,rtol=2.e-6,atol=2.e-6)
    assert not list(tmp_path.iterdir())
    with pytest.raises(MemoryError):
        JointDerivatives(t,theta,x,4,1.e-7,True,scratch,'inverse')


def test_inverse_dense_fallback_preserves_unsafe_rows():
    from fullpf_sr import compact_gradient
    t,theta,x = trial_data('complex')
    op = JointDerivatives(t,theta,x,4,100,True,None,'inverse')
    original = op.receive
    def unsafe(start,data,batch):
        data[3][0] = False
        original(start,data,batch)
    op.receive = unsafe
    ev = mc_evaluation(t,theta,x,3.,4,chains=2,joint=op)
    g,d,info = op.finish(ev)
    refgrad,ref,_ = compact_gradient(t,theta,ev,4,100)
    assert len(d.dense)==7 and info['joint_derivative_fallbacks']==7
    np.testing.assert_allclose(g,refgrad,atol=1.e-11)
    np.testing.assert_allclose(d@g,ref@refgrad,atol=1.e-10)
    np.testing.assert_allclose(d.columns(np.arange(t.nparam)),ref.columns(np.arange(t.nparam)),atol=1.e-10)


@pytest.mark.parametrize('rank',[2,3])
def test_skew_pivots_update_inverse_without_conjugation(rank):
    from fullpf_kernels import _skew_update
    rng=np.random.default_rng(452)
    n=28
    for _ in range(24):
        w=rng.normal(size=(2*rank,n))+1j*rng.normal(size=(2*rank,n))
        s=rng.normal(size=(2*rank,2*rank))+1j*rng.normal(size=(2*rank,2*rank))
        s-=s.T.copy()
        # Force a complete pivot and verify the algebra with an independent LU.
        s[-1,-2]=42j
        s[-2,-1]=-42j
        inv=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        inv-=inv.T.copy()
        ref=inv+w.T@np.linalg.solve(s,w)
        assert _skew_update(inv,s,w)
        np.testing.assert_allclose(inv,ref,rtol=1.e-11,atol=1.e-11)
        np.testing.assert_array_equal(inv,-inv.T)
    before=inv.copy()
    assert not _skew_update(inv,np.zeros_like(s),w)
    np.testing.assert_array_equal(inv,before)


def test_large_cpu_wrapper_solver_options(tmp_path):
    import os
    import subprocess
    # Stub only the Python entry point to examine the generated command.
    stub=tmp_path/'python'
    stub.write_text('#!/bin/bash\nif [[ " $* " == *" --list-seeds "* ]]; then echo -e "0\\tnormal"; else printf "%s\\n" "$@"; fi\n')
    stub.chmod(0o755)
    wrapper=Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT/slurm_fullpf_only_cpu.sh'
    def args(l,**extra):
        env=dict(PATH=f"{tmp_path}:{os.environ['PATH']}",SLURM_CPUS_PER_TASK='3',
                 GEOMETRY='primitive',L1=str(l),L2=str(l),**extra)
        result=subprocess.run(['bash',str(wrapper)],cwd=tmp_path,env=env,
                              capture_output=True,check=True,text=True)
        opts=result.stdout.splitlines()
        return tuple(opts[opts.index(k)+1] for k in ('--sr-dual-max-rows','--sr-blas-threads'))
    assert args(6)==('4095','3')
    assert args(3)==('4096','0')
    assert args(6,COMPACT_SR='0')==('4096','0')
    assert args(6,SR_DUAL_MAX_ROWS='1024',SR_BLAS_THREADS='1')==('1024','1')
