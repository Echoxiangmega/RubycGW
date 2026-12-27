#!/usr/bin/env python3
"""Project multiple branches or sizes on one fixed pairing mode, without refitting."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import numpy as np

import run_unrestricted_vmc as runner
from fullpf_order import distances,layout,_errors,_flavors
from fullpf_vertex import vertex


def _load(path):
    root = Path(path)
    cfg = json.loads((root/'config.json').read_text())
    summary = json.loads((root/'summary.json').read_text())
    if summary.get('sc_status')!='finite_size_only':
        raise ValueError(f'Missing pair blocks in {root}')
    if summary.get('source_theta_sha256'):
        seed = cfg['rng_seed']
    else:
        seed = summary.get('evaluation_rng_seed',cfg['rng_seed']+99173)
    model = tuple(cfg[key] for key in ('t','t1','t2','V'))+(Fraction(summary['Nf'],summary['Ns']),)
    return cfg,summary,seed,model


def project(reference,targets,independent=False):
    """The reference eigenvector only used discovery chains. By default use
    target holdout chains. Fresh, explicitly independent remeasurements may
    use all their chains if their sampling seeds are distinct.
    """
    reference = Path(reference)
    _,ref,ref_seed,model = _load(reference)
    q = np.array([ref['sc_q1'],ref['sc_q2']])
    with np.load(reference/'pair_blocks.npz',allow_pickle=False) as data:
        mode,labels = data['mode'],data['labels']
    if not np.isclose(np.linalg.norm(mode),1.,rtol=0.,atol=1.e-9):
        raise ValueError('Reference mode is not normalized')
    result = dict(reference=str(reference),q=q.tolist(),basis=ref['sc_basis'],
        mode_weights=_flavors(mode),independent_remeasurements=independent,
        note='Fixed projection. Conditional chain errors only. Check convergence and size scaling.',
        projections=[])
    seen = {ref_seed}
    for root in map(Path,targets):
        cfg,summary,seed,key = _load(root)
        if key!=model or summary['sc_basis']!=ref['sc_basis']:
            raise ValueError('Compare identical hoppings, V, filling and pair basis')
        if independent and (seed in seen or not summary.get('source_theta_sha256')
                            or root.resolve()==reference.resolve()):
            raise ValueError('All-chain evaluation needs fresh remeasurements with distinct RNG seeds')
        seen.add(seed)
        g,nf = runner.geometry(cfg)
        if (g.Ns,nf)!=(summary['Ns'],summary['Nf']):
            raise ValueError('Target geometry or filling is inconsistent with its summary')
        if not np.allclose(g.M.T@q,np.rint(g.M.T@q),rtol=0.,atol=1.e-9):
            raise ValueError('Reference momentum is absent on a target torus')
        bonds,dr,expected = layout(g,summary['sc_basis'])
        with np.load(root/'pair_blocks.npz',allow_pickle=False) as data:
            if (not np.array_equal(labels,expected) or not np.array_equal(labels,data['labels'])
                    or not np.array_equal(data['reps'],g.reps) or not np.array_equal(data['torus'],g.M)):
                raise ValueError('Incompatible bond labels or torus')
            start = 0 if independent else summary['sc_discovery_chains']
            pair = data['pair'][start:]
            spatial = data['spatial'][start:] if 'spatial' in data.files else None
        if len(pair)<2 or not np.isfinite(pair).all():
            raise ValueError('Need at least two finite validation chains')
        phase = np.exp(2j*np.pi*np.asarray(g.reps)@q)
        tail = np.einsum('i,cdij,j->cd',mode.conj(),pair,mode,optimize=True)*phase
        _,far = distances(g,bonds)
        m2 = tail.real.mean(axis=1)
        distance = tail.real[:,far].mean(axis=1) if far.any() else None
        row = dict(path=str(root),seed=summary['seed'],Ns=g.Ns,Nf=nf,chains=len(pair),
                   sampling_seed=seed,theta_sha256=summary.get('source_theta_sha256',
                       summary.get('final_parameter_sha256')),
                   m2=float(m2.mean()),m2_error=float(_errors(m2)),
                   far=None if distance is None else float(distance.mean()),
                   far_error=None if distance is None else float(_errors(distance)))
        if spatial is not None:
            extra,_,_ = vertex(spatial,bonds,dr,mode,phase,tail,far)
            row.update(extra)
        result['projections'].append(row)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path,help='Use Q and eigenvector from this discovery set')
    p.add_argument('targets',nargs='+',type=Path)
    p.add_argument('--independent',action='store_true',
                   help='Use all chains of independent measure_fullpf_order.py reruns with fresh RNG seeds')
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    result = project(a.reference,a.targets,a.independent)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    runner.write_json(a.output,result)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
