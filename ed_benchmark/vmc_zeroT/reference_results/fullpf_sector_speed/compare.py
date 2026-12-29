"""Check the two sector searches produced by the same raw input and CLI."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np


def read(f):
    return json.loads(f.read_text())


def compare(ref, candidate, partial=False):
    count = defaultdict(int)
    maximum = defaultdict(float)

    def check(key,x,y):
        if x is None or y is None or isinstance(x,(str,bool)):
            assert x==y, (key,x,y)
            return
        a,b = np.asarray(x),np.asarray(y)
        if a.dtype.kind not in 'fc':
            np.testing.assert_array_equal(a,b,err_msg=key)
            return
        np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-10,err_msg=key)
        error = np.abs(a-b)
        if np.any(np.isfinite(error)):
            maximum[key] = max(maximum[key],float(np.nanmax(error)))

    def files(name):
        paths = sorted(f.relative_to(ref) for f in ref.rglob(name))
        if not partial:
            assert paths and paths==sorted(f.relative_to(candidate) for f in candidate.rglob(name)), name
        for path in paths:
            if not (candidate/path).is_file():
                continue
            count[name] += 1
            yield ref/path,candidate/path

    for old,new in files('sector_coverage.json'):
        a,b=read(old),read(new)
        for k in ('expected','scheduled','not_scheduled'):
            assert a[k]==b[k]
        for x,y in zip(a['selection'],b['selection']):
            for k in ('id','tr_partner','selection_reason'):
                assert x[k]==y[k]
        print('selected',b['scheduled'])
    for old,new in files('raw_sector_screen.json'):
        a,b=read(old),read(new)
        assert a['identity']==b['identity']
        assert len(a['sectors'])==len(b['sectors'])
        for x,y in zip(a['sectors'],b['sectors']):
            for k in ('id','point','momentum','weight','weight_error','weight_imag',
                      'status','pav_E_per_site','pav_E_per_site_error','numerator_per_site','numerator_imag'):
                check('screen_'+k,x.get(k),y.get(k))
        print('completeness',b['weight_completeness_max'],b['energy_completeness_max'])
    for old,new in files('checkpoint.npz'):
        with np.load(old) as a,np.load(new) as b:
            if partial and int(b['step'])<int(a['step']):
                continue
            for k in ('theta','step','occ','rng'):
                check(k,a[k],b[k])
            u,v = [json.loads(str(z['history'])) for z in (a,b)]
            assert len(u)==len(v)
            for x,y in zip(u,v):
                for k in ('E_per_site','reweighted_E_per_site','accepted','backtracks',
                          'unique','moved','ess_fraction'):
                    check(k,x[k],y[k])
    for old,new in files('sector_result.json'):
        a,b=read(old),read(new)
        assert a['complete'] and b['complete']
        assert a['best']['kind']==b['best']['kind']
        assert len(a['results'])==len(b['results'])
        for x,y in zip(a['results'],b['results']):
            assert x.get('spec')==y.get('spec') and x['kind']==y['kind']
            for k in ('E_per_site','E_per_site_error'):
                check('validation_'+k,x[k],y[k])
    for old,new in files('summary.json'):
        a,b=read(old),read(new)
        for k in ('E_per_site','chain_error_per_site','sc_m2_cv','sc_far_cv',
                  'sc_vertex_m2_cv','sc_vertex_far_cv','sc_lambda_max','nk_sum',
                  'S_LC_same','S_LC_opposite','S_CO_intertriangle_qmax',
                  'competition_LC_opposite_qmax','competition_CO_full_qmax','competition_CDW_full_qmax'):
            if k in a or k in b:
                check(k,a[k],b[k])
    for old,new in files('quantum_numbers.json'):
        u,v = [read(f)['unitary_checks'] for f in (old,new)]
        assert u.keys()==v.keys()
        for name,row in u.items():
            for k,x in row.items():
                check('unitary',x,v[name][k])
    def verify_charge_grid(old, new):
        # The old grid rounded q to 10 decimals. Compare both results to
        # the SAME real-space matrix, Fourier transformed independently
        # on each grid. The new q grid must restore Fourier completeness.
        np.testing.assert_array_equal(old['q'],np.round(new['q'],10))
        reps=old['reps']
        nc=len(reps)
        for data in (old,new):
            u=np.exp(-2j*np.pi*(data['q']@reps.T))/np.sqrt(nc)
            if data is new:
                np.testing.assert_allclose(u.conj().T@u,np.eye(nc),atol=1e-13,rtol=0)
            for key,source in [('structure','second'),('structure_connected','connected')]:
                real=old[source].reshape(nc,4,nc,4)
                expected=np.einsum('qr,rasb,qs->qab',u.conj(),real,u,optimize=True)
                np.testing.assert_allclose(data[key],expected,atol=1e-12,rtol=1e-12)
                check('charge_fourier_residual',data[key],expected)
                delta=float(np.max(abs(old[key]-new[key])))
                maximum['charge_grid_change']=max(maximum['charge_grid_change'],delta)
            # Absolute phases and bases of degenerate modes need not agree.
            m,v=data['structure'],data['leading_mode']
            np.testing.assert_allclose(np.linalg.norm(v,axis=1),1.,atol=1e-12,rtol=0)
            value=np.linalg.eigvalsh(m)[:,-1]
            np.testing.assert_allclose(np.einsum('qij,qj->qi',m,v),value[:,None]*v,
                                       atol=1e-12,rtol=1e-12)

    for name in ('pair_blocks.npz','correlations.npz','pseudospin_co_correlations.npz','final_params.npz'):
        for old,new in files(name):
            with np.load(old) as a,np.load(new) as b:
                assert set(a)==set(b)
                if name=='pseudospin_co_correlations.npz':
                    verify_charge_grid(a,b)
                for k in a:
                    if name=='pseudospin_co_correlations.npz' and k in (
                            'structure','structure_connected','leading_mode'):
                        continue  # independently checked above
                    # An eigenvector can have arbitrary phase. Compare the
                    # underlying pair blocks and the scalar held-out estimates.
                    if k!='mode':
                        check(name,a[k],b[k])
    print('counts',dict(count))
    print('maxima',json.dumps(dict(maximum),sort_keys=True))
    return maximum


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('ref',type=Path)
    ap.add_argument('candidate',type=Path)
    ap.add_argument('--partial',action='store_true')
    compare(**vars(ap.parse_args()))
