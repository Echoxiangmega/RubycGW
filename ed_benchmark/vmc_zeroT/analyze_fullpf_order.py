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
    from fullpf_stats import check_final_checkpoint
    check_final_checkpoint(root,summary)
    config = json.loads((root/'config.json').read_text())
    with np.load(root/'pair_blocks.npz',allow_pickle=False) as z:
        torus = z['torus']
        mode = z['mode']
    if summary.get('sc_status') != 'finite_size_only':
        raise ValueError(f'Missing independent pair estimates in {root}')
    n = summary['Ns']
    seed = config.get('rng_seed')
    if seed is not None and not summary.get('source_theta_sha256'):
        seed += 99173
    seed = summary.get('evaluation_rng_seed',seed)
    model = [config[k] for k in ('t','t1','t2','V','backflow','jastrow_shells')]
    # Compare normalized rhombus shapes in the physical 120-degree metric.
    shape = torus.T@np.array([[1.,-.5],[-.5,1.]])@torus/(n/6)
    return dict(model=model, filling=str(Fraction(summary['Nf'],n)),shape=shape,
                ns=n,seed=config['seed'],sampling_seed=seed,basis=summary['sc_basis'],mode=mode,
                q=np.array([summary['sc_q1'],summary['sc_q2']]),
                m2=summary['sc_m2_cv'],m2_se=summary['sc_m2_cv_error'],
                far=summary['sc_far_cv'],far_se=summary['sc_far_cv_error'],
                eigenvalue=summary['sc_lambda_cv'],eigenvalue_se=summary['sc_lambda_cv_error'],
                path=str(root),**{k:x for k,x in summary.items() if k.startswith(('sc_wick_','sc_vertex_'))})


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


def common_mode(points, fixed_q=None,select_by='full'):
    """Select one mode for every size using only the training chains.

    Average the normalized C matrices, not eigenvectors (which carry arbitrary
    phases). Project held-out chains independently on that one frozen mode.
    """
    import run_unrestricted_vmc as runner
    from fullpf_order import layout, distances, _errors, _flavors
    from fullpf_seeds import spectrum
    if not points:
        raise ValueError('No sizes')
    points = sorted(points,key=lambda p:p['ns'])
    bank = []
    for item in points:
        if any(item[k]!=points[0][k] for k in ('model','filling','basis')):
            raise ValueError('Require identical model, density, correlations and pair basis')
        root = Path(item['path'])
        g,nf = runner.geometry(json.loads((root/'config.json').read_text()))
        bonds,_,labels = layout(g,item['basis'])
        k = spectrum(g)[0]
        with np.load(root/'pair_blocks.npz',allow_pickle=False) as data:
            if (not np.array_equal(data['labels'],labels) or not np.array_equal(data['reps'],g.reps)
                    or not np.array_equal(data['torus'],g.M) or item['ns']!=g.Ns
                    or item['filling']!=str(Fraction(nf,g.Ns))):
                raise ValueError(f'Inconsistent geometry, filling or pair labels in {root}')
            blocks = data['pair']
        if (len(blocks)<4 or blocks.shape[1:]!=(g.num_cells,len(labels),len(labels))
                or not np.isfinite(blocks).all()):
            raise ValueError(f'Invalid independent chain blocks in {root}')
        split = len(blocks)//2
        bank.append((g,k,blocks[:split].mean(0),blocks[split:],distances(g,bonds)[1]))
    q = bank[0][1] if fixed_q is None else np.asarray(fixed_q,dtype=float).reshape(1,2)%1.
    for g,_,_,_,_ in bank:
        winding = q@g.M
        q = q[np.all(np.abs(winding-np.rint(winding))<1.e-9,axis=1)]
    if not len(q):
        raise ValueError('Requested pair momentum is absent on at least one torus')
    def phases(g):
        return np.exp(2j*np.pi*q@np.asarray(g.reps).T)
    if select_by not in ('full','far'):
        raise ValueError('Select the reference from full or far pair matrices')
    def matrix(g,training,far):
        phase = phases(g)
        if select_by=='far':
            if not far.any():
                raise ValueError('Cannot fit a far mode without disjoint far supports on every torus')
            # This distance-restricted matrix need not be positive. Its
            # eigenvalue is only a training score, never the reported lambda.
            return np.tensordot(phase[:,far],training[far],axes=1)/far.sum()
        return np.tensordot(phase,training,axes=1)
    mean = sum(matrix(g,training,far) for g,_,training,_,far in bank)/len(bank)
    mean = .5*(mean+mean.conj().swapaxes(1,2))
    eigen,vectors = np.linalg.eigh(mean)
    peak = int(np.argmax(eigen[:,-1]))
    v = vectors[peak,:,-1].copy()
    v *= np.exp(-1j*np.angle(v[np.argmax(abs(v))]))
    selected = []
    for p, (g,_,_,holdout,far) in zip(points,bank):
        values = np.einsum('i,cdij,j->cd',v.conj(),holdout,v,optimize=True)*phases(g)[peak]
        test = values.sum(1).real
        tail = values[:,far].mean(1).real if far.any() else None
        # Discard the old mode's Wick projection before recomputing this one.
        base = {k:x for k,x in p.items() if not k.startswith(('sc_wick_','sc_vertex_'))}
        with np.load(Path(p['path'])/'pair_blocks.npz',allow_pickle=False) as archive:
            if 'spatial' in archive.files:
                from fullpf_vertex import vertex
                greens = archive['spatial'][-len(holdout):]
                bonds,dr,_ = layout(g,p['basis'])
                extra,_,_ = vertex(greens,bonds,dr,v,phases(g)[peak],values,far)
                base.update(extra)
                del greens
        selected.append(dict(base,q=q[peak],mode=v,discovery_q=p['q'].tolist(),
             discovery_overlap=float(abs(np.vdot(p['mode'],v))),
             m2=float(test.mean()/g.num_cells),m2_se=float(_errors(test)/g.num_cells),
             far=None if tail is None else float(tail.mean()),
             far_se=None if tail is None else float(_errors(tail)),
             eigenvalue=float(test.mean()),eigenvalue_se=float(_errors(test))))
    out = screen(selected)
    from fullpf_mixed import mode_digest
    signature = np.array([*points[0]['model'][:4],float(Fraction(points[0]['filling']))],float)
    digest = mode_digest(signature,q[peak:peak+1],v[None],np.asarray(labels,np.int64))
    out['common_mode'] = dict(q=q[peak].tolist(),momenta_considered=len(q),mode_sha256=digest,
        selection='pooled training chains, equal weight per size, held-out estimates',
        select_by=select_by,
        training_eigenvalue=float(eigen[peak,-1]),weights=_flavors(v),
        components=[dict(a=a,b=b,dx=dx,dy=dy,real=z.real,imag=z.imag)
                    for z,(a,b,dx,dy) in zip(v,labels)])
    out['caveat'] += ' Conditional on one shared mode. Do not choose Q or branches from holdout results.'
    return out


def frozen_mixed(points):
    """Screen only the same frozen Fourier coefficients and bond basis."""
    from fullpf_mixed import mode_digest
    rows = []
    digest = None
    for p in points:
        root = Path(p['path'])
        summary = json.loads((root/'summary.json').read_text())
        if summary.get('sc_mixed_status')!='finite_size_only':
            raise ValueError(f'Missing origin-resolved mixed-mode measurement in {root}')
        with np.load(root/'mixed_pair_mode.npz',allow_pickle=False) as z:
            q,coeff,labels,sig = z['q'],z['coeff'],z['labels'],z['signature']
        code = mode_digest(sig,q,coeff,labels)
        if summary.get('sc_mixed_mode_sha256')!=code:
            raise ValueError('Saved coefficients do not match the mixed pair summary')
        if digest is not None and code!=digest:
            raise ValueError('Use --mixed-mode with the same reference for all sizes')
        digest = code
        r = {k:v for k,v in p.items() if not k.startswith(('sc_vertex_','sc_wick_'))}
        r.update(mode=coeff.ravel(),q=q)
        for name,key in [('eigenvalue','lambda'),('m2','m2'),('far','far')]:
            r[name] = summary['sc_mixed_'+key+'_cv']
            r[name+'_se'] = summary['sc_mixed_'+key+'_cv_error']
        for key,value in summary.items():
            if key.startswith(('sc_mixed_vertex_','sc_mixed_wick_')):
                r[key.replace('sc_mixed_','sc_',1)] = value
        rows.append(r)
    report = screen(rows)
    report['frozen_mixed_mode_sha256'] = digest
    return report


def rational(token):
    return float(Fraction(token))



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', type=Path, nargs='+',help='Directories containing config.json and summary.json')
    p.add_argument('--output',type=Path)
    p.add_argument('--common-mode',action='store_true',
                   help='Select a shared pair eigenvector and Q on pooled discovery chains')
    p.add_argument('--fixed-q',nargs=2,type=rational,metavar=('Q1','Q2'),
                   help='Restrict the shared mode to a preselected pair momentum, e.g. 1/3 1/3')
    p.add_argument('--select-by',choices=('full','far'),default='full',
                   help='Select a common single-Q mode from the full or far-shell matrix on discovery chains')
    p.add_argument('--mixed-mode',action='store_true',help='Compare measurements of the same saved mixed-Q profile')
    a = p.parse_args()
    if a.select_by=='far' and not (a.common_mode or a.fixed_q is not None):
        p.error('--select-by far requires --common-mode or --fixed-q')
    if a.mixed_mode and (a.common_mode or a.fixed_q is not None):
        p.error('Frozen mixed and single-Q projections are separate analyses')
    points = [load_point(x) for x in a.runs]
    if a.mixed_mode:
        result = frozen_mixed(points)
    else:
        result = common_mode(points,a.fixed_q,a.select_by) if a.common_mode or a.fixed_q is not None else screen(points)
    data = json.dumps(result, indent=2, allow_nan=False)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(data+'\n')
    print(data)


if __name__ == '__main__':
    main()
