"""Stochastic step controls must constrain wavefunction change and hold out chains."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial,primitive_geometry,Evaluation,FiniteDepthBFGS
from unrestricted_optimization import (split_chains,subset_evaluation,
    limit_wavefunction_step,validation_check)


def evaluation(local,weights=None):
    local = np.asarray(local,complex)
    n = len(local)
    weights = np.ones(n)/n if weights is None else np.asarray(weights,float)
    weights /= weights.sum()
    e = float((weights@local).real)
    return Evaluation(np.arange(n)[:,None],np.zeros(n,complex),weights,e,local,
                      float(weights@abs(local-e)**2),ess=float(1/(weights@weights)))


def test_ess_is_weight_concentration_and_subsets_renormalize():
    e = evaluation(np.arange(16))
    assert e.ess==16
    concentrated = evaluation(np.arange(16),[1.]+[0.]*15)
    assert concentrated.ess==1
    mask = np.arange(16)%4<3
    fit = subset_evaluation(e,mask,3)
    assert fit.ess==pytest.approx(12) and fit.weights.sum()==pytest.approx(1)
    np.testing.assert_allclose(fit.energy,np.arange(16)[mask].mean())


def test_holdout_reserves_whole_chains_not_time_adjacent_frames():
    fit,held,nfit,nheld = split_chains(64,8,.25)
    assert (nfit,nheld)==(6,2)
    for chain in range(8):
        assert np.all(fit[chain::8]==fit[chain])
        assert np.all(held[chain::8]==held[chain])
    assert fit.sum()==48 and held.sum()==16
    for n,chains,fraction in [(64,1,.25),(64,8,0.),(8,8,.25)]:
        fit,held,_,_ = split_chains(n,chains,fraction)
        assert fit.all() and held is None


def test_holdout_rejects_training_improvement_that_does_not_generalize():
    fit,held,nfit,nheld = split_chains(64,8,.25)
    old = evaluation(np.zeros(64))
    proposed = evaluation(np.where(fit,-2.,.5))
    assert proposed.energy<old.energy
    good,info = validation_check(subset_evaluation(old,held,nheld),
                                subset_evaluation(proposed,held,nheld),nheld,.3)
    assert not good and info['validation_energy_change']==.5
    improved = evaluation(np.full(64,-.25))
    assert validation_check(subset_evaluation(old,held,nheld),
                            subset_evaluation(improved,held,nheld),nheld,.3)[0]
    # A decreasing estimate still fails when its held-out weights collapse.
    after = evaluation(np.full(16,-1.),[1.]+[0.]*15)
    assert not validation_check(evaluation(np.zeros(16)),after,2,.3)[0]


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_streamed_block_trust_limits_complex_tangent_without_a_jacobian(ansatz):
    rng = np.random.default_rng(216)
    t = FullSpaceTrial(primitive_geometry(2,2),6,ansatz)
    theta = t.initialize(jitter=.06)+rng.normal(size=t.nparam)*.005
    occ = np.array([np.sort(rng.choice(24,6,False)) for _ in range(12)])
    ev = evaluation(np.arange(12))
    ev.occ = occ
    ev.weights = np.arange(1,13)/78
    delta = rng.normal(size=t.nparam)*.4
    limited,info = limit_wavefunction_step(t,theta,ev,delta,3,.07)
    o = t.logderivatives(occ,theta)
    cuts = (0,2*t.norb,2*t.norb+t.nj,t.nparam)
    for k,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        z = o[:,lo:hi]@limited[lo:hi]
        std = np.sqrt(ev.weights@abs(z-ev.weights@z)**2)
        assert std<=.07*(1+1e-10)
        assert np.linalg.norm(limited[lo:hi])<=np.linalg.norm(delta[lo:hi])
    assert np.linalg.norm(limited)>0
    assert len(info)==6
    unchanged,info = limit_wavefunction_step(t,theta,ev,delta,3,0.)
    np.testing.assert_array_equal(unchanged,delta);assert not info


def test_failed_step_reuses_scale_and_preserves_history_until_repeated_failure():
    b = FiniteDepthBFGS(15)
    b.update(np.ones(3),np.ones(3)*2)
    assert not b.record_step(False,.125)
    assert len(b.history)==1 and b.step_scale==.0625 and b.steps==1
    assert not b.record_step(True,.03125)
    assert b.step_scale==.046875 and b.reject_streak==0
    for _ in range(2):assert not b.record_step(False,.01)
    assert b.record_step(False,.001)
    assert not b.history and b.steps==0 and b.reject_streak==0


def test_control_settings_can_change_without_changing_physical_resume_settings():
    from run_unrestricted_vmc import check_resume_settings
    saved = dict(nf=6,validation_fraction=.25,max_backtracks=6,wavefunction_radius=.1)
    check_resume_settings(saved,dict(saved,max_backtracks=12,wavefunction_radius=.05))
    with pytest.raises(ValueError):check_resume_settings(saved,dict(saved,nf=8))


@pytest.mark.parametrize('old_controls',[None,1])
def test_old_v2_checkpoint_migrates_curvature_but_keeps_parameters_and_rng(tmp_path,old_controls):
    import json
    from run_unrestricted_vmc import parser,worker
    a = vars(parser().parse_args([]))
    a.update(nf=2,ansatz='pfaffian',optimizer='bfgs',V=1.5,seed='random',
        run_dir=str(tmp_path),output=str(tmp_path),reference=None,steps=2,samples=32,
        eval_samples=32,chains=4,burn=1,eval_burn=1,thin=1,chunk_size=16,bfgs_depth=15)
    worker(a)
    with np.load(tmp_path/'checkpoint.npz') as z:
        data = {k:z[k].copy() for k in z.files if k not in (
            'optimizer_controls_version','bfgs_step_scale','bfgs_reject_streak','bfgs_validation_fraction')}
    if old_controls is not None:
        data.update(optimizer_controls_version=old_controls,bfgs_step_scale=.5,
                    bfgs_reject_streak=1,bfgs_validation_fraction=.25)
    np.savez_compressed(tmp_path/'checkpoint.npz',**data)
    worker(dict(a,steps=3,resume=True))
    event = json.loads((tmp_path/'resume_events.json').read_text())[-1]
    assert event['optimizer_controls_migrated']
    assert event['sampler_rng_restored'] and not event['optimizer_history_restored']
    with np.load(tmp_path/'checkpoint.npz') as z:
        assert int(z['step'])==3 and int(z['optimizer_controls_version'])==2
        assert float(z['bfgs_validation_fraction'])==.25
