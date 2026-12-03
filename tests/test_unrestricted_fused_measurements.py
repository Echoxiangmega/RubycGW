"""Independent dense-amplitude and separate-pass checks for the fast path."""
import sys
from pathlib import Path
import csv
import json

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ed_benchmark/vmc_zeroT'))
from unrestricted_ansatz import FullSpaceTrial,primitive_geometry,mc_evaluation,Metropolis
from unrestricted_observables import OrderAccumulator,measure_orders
from geometry import make_ring3_supercell


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
@pytest.mark.parametrize('backflow',[False,True])
def test_prepared_amplitudes_match_dense_with_complex_correlators(ansatz,backflow):
    rng = np.random.default_rng(751)
    t = FullSpaceTrial(primitive_geometry(2,2),6,ansatz,backflow)
    theta = t.initialize(jitter=.05)
    m,_,_ = t.unpack(theta)
    theta = t.pack(m,rng.normal(size=t.nj)*.07,
                   (rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.04)
    occ = np.array([np.sort(rng.choice(24,6,replace=False)) for _ in range(40)])
    prepared = t.prepare(theta)
    expected = t.logpsi(occ,theta)
    np.testing.assert_allclose(np.exp(prepared.logpsi(occ)-expected),1.,atol=2e-10)
    # A prepared object owns a parameter snapshot, not a mutable theta alias.
    theta += .005*rng.normal(size=len(theta))
    np.testing.assert_allclose(np.exp(prepared.logpsi(occ)-expected),1.,atol=2e-10)
    # Sparse exact-node states must retain the same zero support.
    if ansatz == 'pfaffian' and not backflow:
        f = np.zeros((24,24),complex)
        for i in range(0,6,2):f[i,i+1]=1.;f[i+1,i]=-1.
        th = t.pack(f)
        x = np.array([[0,1,2,3,4,5],[0,1,2,3,4,6]])
        np.testing.assert_array_equal(np.isfinite(t.prepare(th).logpsi(x).real),[True,False])


@pytest.mark.parametrize('ansatz',['slater','pfaffian'])
def test_fused_pass_matches_separate_energy_and_all_observables(tmp_path,monkeypatch,ansatz):
    import unrestricted_observables as uo
    monkeypatch.setattr(uo,'plot_maps',lambda *args:None)
    rng = np.random.default_rng(752)
    g = make_ring3_supercell(1,1,t1=-.5,t2=.5)
    t = FullSpaceTrial(g,4,ansatz,backflow=True)
    theta = t.initialize(jitter=.07)
    m,_,_ = t.unpack(theta)
    theta = t.pack(m,rng.normal(size=t.nj)*.03,
                   (rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.02)
    occ = np.array([np.sort(rng.choice(g.Ns,4,replace=False)) for _ in range(32)])
    standalone = tmp_path/'separate';fused = tmp_path/'fused'
    standalone.mkdir();fused.mkdir()
    ev = mc_evaluation(t,theta,occ,1.5,8,chains=4)
    baseline = measure_orders(t,theta,ev,standalone,chunk=8,chains=4,pair_samples=8,pair_origins=2)
    accumulator = OrderAccumulator(t,np.full(len(occ),1/len(occ)))
    seen = []
    def consume(start,n,hop):
        seen.append(len(n));accumulator.consume(start,n,hop)
    shared = mc_evaluation(t,theta,occ,1.5,8,chains=4,hop_observer=consume)
    np.testing.assert_allclose(shared.local,ev.local,atol=2e-12)
    assert max(seen)<=8 and sum(seen)==32
    def forbidden(*args,**kwargs):
        raise AssertionError('A second hopping pass was attempted')
    monkeypatch.setattr(uo,'hop_estimators',forbidden)
    result = measure_orders(t,theta,shared,fused,chunk=8,chains=4,
                           pair_samples=8,pair_origins=2,accumulated=accumulator)
    assert result['hopping_measurement']=='fused_energy_and_orders'
    for key,value in baseline.items():
        # Wall-clock diagnostics are not equal-time physical observables.
        if isinstance(value,(int,float)) and key!='pair_measurement_seconds':
            np.testing.assert_allclose(result[key],value,atol=2e-11,equal_nan=True,err_msg=key)
    for name in ('correlations.npz','pair_correlations.npz'):
        with np.load(standalone/name) as a,np.load(fused/name) as b:
            for key in a.files:
                np.testing.assert_allclose(a[key],b[key],atol=2e-11,err_msg=key)


def test_prepared_kernel_on_larger_torus_and_progress_preserves_chain():
    rng = np.random.default_rng(753)
    t = FullSpaceTrial(make_ring3_supercell(2,2,t1=-.5,t2=.5),18)
    theta = t.initialize('random_pair',jitter=.04)
    m,_,_ = t.unpack(theta)
    theta = t.pack(m,rng.normal(size=t.nj)*.03,
                   (rng.normal(size=t.nb)+1j*rng.normal(size=t.nb))*.02)
    occ = np.array([np.sort(rng.choice(t.g.Ns,18,replace=False)) for _ in range(8)])
    np.testing.assert_allclose(np.exp(t.prepare(theta).logpsi(occ)-t.logpsi(occ,theta)),1.,atol=2e-10)
    a = Metropolis(t,theta,rng_seed=12,chains=4,sweep_size=2)
    b = Metropolis(t,theta,rng_seed=12,chains=4,sweep_size=2)
    events = []
    x,xa = a.draw(theta,16,burn=1,thin=1)
    y,ya = b.draw(theta,16,burn=1,thin=1,progress=lambda *event:events.append(event))
    np.testing.assert_array_equal(x,y);assert xa==ya
    assert events[0][0]==0 and events[-1][0]==events[-1][1]


def test_worker_reports_stages_and_reuses_energy_hops(tmp_path,capsys):
    from run_unrestricted_vmc import parser,worker
    a = vars(parser().parse_args([]))
    a.update(nf=2,ansatz='pfaffian',optimizer='bfgs',V=1.5,seed='random_pair',
        run_dir=str(tmp_path),output=str(tmp_path),reference=None,steps=1,samples=8,
        eval_samples=16,chains=4,burn=0,eval_burn=0,thin=1,sweep_size=1,
        chunk_size=8,bfgs_depth=3,measure_orders=True,pair_samples=0,log_level='verbose')
    worker(a)
    log = capsys.readouterr().out
    for label in ('[worker]','[init]','[step]','[sampling ','[energy ',
                  '[gradient ','[line-search]','[final] fused energy'):
        assert label in log
    summary = json.loads((tmp_path/'summary.json').read_text())
    assert summary['hopping_measurement']=='fused_energy_and_orders'


def test_low_ess_proposal_skips_local_energy(monkeypatch):
    from unrestricted_ansatz import InsufficientESS
    t = FullSpaceTrial(primitive_geometry(2,2),2,backflow=False)
    occ = np.array([[0,1],[2,3],[4,5],[6,7],[8,9],[10,11]])
    theta = t.initialize('random_pair')
    ref = mc_evaluation(t,theta,occ,1.5,8)
    f = np.ones((24,24),complex)*1e-8
    f = np.triu(f,1);f-=f.T;f[0,1]=1.;f[1,0]=-1.
    proposal = t.pack(f)
    def forbidden(*args,**kwargs):
        raise AssertionError('Local energy evaluated despite unusable ESS')
    monkeypatch.setattr(t,'local_energies',forbidden)
    with pytest.raises(InsufficientESS) as error:
        mc_evaluation(t,proposal,occ,1.5,8,reference=ref,min_ess=3.)
    assert 1 <= error.value.ess < 3
