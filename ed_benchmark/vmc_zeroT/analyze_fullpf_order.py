#!/usr/bin/env python3
"""Finite-size screen for preselected unrestricted VMC runs at one filling."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import numpy as np


def load_point(path):
    path = Path(path)
    root = path.parent if path.name=='summary.json' else path
    summary = json.loads((root/'summary.json').read_text())
    config = json.loads((root/'config.json').read_text())
    with np.load(root/'pair_blocks.npz',allow_pickle=False) as z:
        torus = z['torus']
        mode = z['mode']
    if summary.get('sc_status') != 'finite_size_only':
        raise ValueError(f'Missing independent pair estimates in {root}')
    n = summary['Ns']
    model = [config[k] for k in ('t','t1','t2','V','backflow','jastrow_shells')]
    # Compare normalized rhombus shapes in the physical 120-degree metric.
    shape = torus.T@np.array([[1.,-.5],[-.5,1.]])@torus/(n/6)
    return dict(model=model, filling=str(Fraction(summary['Nf'],n)),shape=shape,
                ns=n,seed=config['seed'],basis=summary['sc_basis'],mode=mode,
                q=np.array([summary['sc_q1'],summary['sc_q2']]),
                m2=summary['sc_m2_cv'],m2_se=summary['sc_m2_cv_error'],
                far=summary['sc_far_cv'],far_se=summary['sc_far_cv_error'],
                eigenvalue=summary['sc_lambda_cv'],eigenvalue_se=summary['sc_lambda_cv_error'],
                path=str(root))


def fit(ns, y, se, power):
    x = (np.asarray(ns)/6.)**(-power)
    design = np.column_stack((np.ones(len(x)), x))
    w = 1./np.asarray(se)
    mat = design*w[:,None]
    inv = np.linalg.inv(mat.T@mat)
    beta = inv@(mat.T@(w*y))
    chi2 = np.linalg.norm((design@beta-y)*w)**2
    # Never downscale the supplied MC error for an unusually close fit.
    reduced = chi2/(len(x)-2)
    err = np.sqrt(inv[0,0]*max(1.,reduced))
    return dict(power=power,intercept=float(beta[0]),standard_error=float(err),
                slope=float(beta[1]),reduced_chi_squared=float(reduced))


def screen(points):
    if not points:
        raise ValueError('No sizes')
    points = sorted(points,key=lambda p:p['ns'])
    last = points[-1]
    ns = [p['ns'] for p in points]
    if len(set(ns)) != len(ns):
        raise ValueError('Supply one preselected run per size. Do not select by pair signal.')
    warnings = []
    for p in points:
        if any(p[k]!=last[k] for k in ('model','filling','basis')):
            raise ValueError('Compare identical model, density, correlations and pair basis')
        if not np.allclose(p['shape'],last['shape']):
            warnings.append('different_torus_shapes')
        if not np.allclose(p['q'],last['q']):
            warnings.append('different_discovery_momenta')
        p['mode_overlap'] = float(abs(np.vdot(last['mode'],p['mode'])))
        if p['mode_overlap'] < .7:
            warnings.append('unstable_discovery_mode')
    if len(ns)<3:
        warnings.append('need_at_least_three_sizes')
    if any(p[k] is None or not np.isfinite(p[k]) for p in points
           for k in ('m2','m2_se','far','far_se')) or any(
               p[k]<=0 for p in points for k in ('m2_se','far_se') if p[k] is not None):
        warnings.append('missing_far_shell_or_uncertainty')
    rows = [{k:v for k,v in p.items() if k not in ('mode','shape','q')} |
            {'q':p['q'].tolist(), 'shape':p['shape'].tolist()} for p in points]
    report = dict(status='inconclusive',warnings=sorted(set(warnings)),points=rows,
                  caveat='Exploratory finite-size screen. No stiffness or thermodynamic proof. '
                         'Check convergence and mode stability independently.')
    if warnings:
        return report
    fits = {name:[fit(ns,[p[name] for p in points],[p[name+'_se'] for p in points],power)
                  for power in (.5,1.)] for name in ('m2','far')}
    report['fits'] = fits
    if all(f['intercept'] > 2*f['standard_error'] for group in fits.values() for f in group):
        report['status'] = 'positive_pair_order_trend'
    elif all(abs(f['intercept']) <= 2*f['standard_error'] for group in fits.values() for f in group):
        report['status'] = 'compatible_with_zero'
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path, nargs='+',help='Directories containing config.json and summary.json')
    p.add_argument('--output',type=Path)
    a = p.parse_args()
    result = screen([load_point(x) for x in a.runs])
    data = json.dumps(result, indent=2, allow_nan=False)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(data+'\n')
    print(data)


if __name__ == '__main__':
    main()
