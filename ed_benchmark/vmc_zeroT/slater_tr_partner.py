"""Exact antiunitary conjugate of a nonself-conjugate native Slater state."""
from pathlib import Path
import numpy as np
from fullpf_symmetry import projectors
from fullpf_sector_search import momentum_label
from run_fullpf_vap import digest,save_npz
from run_unrestricted_vmc import write_json
from remeasure_vmc_competitors import read

def conjugate(t,theta,original,partner_row):
    if original.get('time_reversal'):raise ValueError('Real state has no distinct complex partner')
    p=projectors(t.g,momentum_label(t.g,original['q']),original['point'])
    q=projectors(t.g,partner_row['momentum'],partner_row['point'])
    if (not np.array_equal(p.forward,q.forward) or not np.allclose(p.coeff.conj(),q.coeff,atol=1e-11,rtol=0)
        or not np.array_equal(getattr(p,'gauge_mask',None),getattr(q,'gauge_mask',None))):
        raise ValueError('Requested Slater partner is not the exact conjugate projector')
    Q,j,eta=t.unpack(theta)
    return t.pack(Q.conj(),j.conj(),eta.conj()),q.description()

def save_partner(t,best,row,partner_row,dest):
    """Save full-space conjugate, energy inherited by exact antiunitarity."""
    if row['id']==partner_row['id']:return None
    if row['real_sector']:raise ValueError('Real sector should map to itself')
    src=Path(best['state']);cfg=read(src/'config.json');report=read(src/'summary.json')
    theta=np.load(src/'final_params.npz',allow_pickle=False)['theta']
    if digest(theta)!=report['final_parameter_sha256']:raise ValueError('Slater TR source changed')
    u,p=conjugate(t,theta,cfg['projection'],partner_row)
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    sha=digest(u)
    info=dict(source_state=str(src),source_parameter_sha256=digest(theta),parameter_sha256=sha,
              projection=p,E_per_site=best['E_per_site'],E_per_site_error=best.get('E_per_site_error'),
              exact_conjugation=True,independent_mc=False,ansatz='slater',restricted_chart=False,
              note='Equal energy expectation by time reversal, no separate VMC optimization or measurement')
    f=dest/'partner.json'
    if f.exists():
        if read(f)!=info or digest(np.load(dest/'final_params.npz',allow_pickle=False)['theta'])!=sha:
            raise ValueError('Existing Slater partner differs from exact source')
        return str(dest)
    model={k:cfg[k] for k in ('geometry','L1','L2','t','t1','t2','V','filling','nf','Ns','Nf','seed',
                             'backflow','jastrow_shells','rng_seed','trial_kind','kernel_backend','nparam') if k in cfg}
    model.update(ansatz='slater',projection=p,restricted_chart=False,steps=0,source_run=str(src),
                 source_theta_sha256=digest(theta),exact_TR_partner=True)
    summary=dict(model,steps_completed=0,final_parameter_sha256=sha,
                 E_per_site=info['E_per_site'],chain_error_per_site=info['E_per_site_error'],
                 energy_measurement='inherited_exact_TR_conjugation')
    save_npz(dest/'final_params.npz',theta=u);write_json(dest/'config.json',model)
    write_json(dest/'summary.json',summary);write_json(f,info)
    return str(dest)
