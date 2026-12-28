"""Synthetic index test for legacy fields, moved parents and V sweep selection."""
import json
from pathlib import Path
import tempfile
import numpy as np
import hashlib
from collect_fullpf_vap_scan import collect, curve_points, main


def write(root,cfg,summary,theta=None):
    root.mkdir(parents=True,exist_ok=True)
    (root/'config.json').write_text(json.dumps(cfg))
    (root/'summary.json').write_text(json.dumps(summary))
    if theta is not None:
        np.savez(root/'final_params.npz',theta=theta)


def test_scan():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)/'projected'; raw_root=Path(temp)/'raw'
        model=dict(geometry='primitive',L1=2,L2=2,Ns=24,Nf=6,nf=6,t=1.,t1=-.5,t2=.5,
                   backflow='bond',jastrow_shells=4)
        sector=dict(q=[0.,0.],point='c3',time_reversal=True,phase=0.,images=12)
        for V in (3.,4.):
            for b in (0,1):
                # Deliberately identical hash across V; V metadata must
                # disambiguate when the original parent path is gone.
                th=np.array([float(b),1.])
                sha=hashlib.sha256(th.tobytes()).hexdigest()
                raw=raw_root/f'V{V}_seed{b}'
                old=dict(**model,V=V,seed=f'seed{b}',trial_kind='fullpf_only')
                rawval=V+b+.123
                write(raw,old,dict(**old,final_parameter_sha256=sha,E_per_site=-V-b,
                      S_LC_same=rawval,S_LC_opposite=rawval+.1,CO_ps_even_xy_qmax=.2,
                      S_CO_N_over_Ntriangle=.04),th)
                run=root/f'V{V}_seed{b}'/'target'
                cfg=dict(**model,V=V,seed=f'seed{b}',trial_kind='fullpf_vap',projection=sector,
                         source_run='/old/moved/raw',source_theta_sha256=sha,source_projection=None)
                write(run,cfg,dict(**model,V=V,final_parameter_sha256=sha,
                     steps_completed=4,projection=sector,E_per_site=-V+b),th)
                out=run.parent/'order'
                measure=dict(**model,V=V,seed=f'seed{b}',trial_kind='fullpf_vap_measurement',
                             projection=sector,source_run=str(run),source_theta_sha256=sha)
                write(out,measure,dict(**model,V=V,source_theta_sha256=sha,
                     S_LC_same=rawval+2,S_LC_opposite=rawval+2.1,CO_ps_even_xy_qmax=.3,
                     S_CO_N_over_Ntriangle=.05,observable_samples=32))
        rows,warnings=collect(root,[raw_root])
        assert not warnings,warnings
        assert len(rows)==8,len(rows)
        chosen=curve_points(rows)
        assert len(chosen)==4
        for x in chosen:
            # Raw lowest-energy branch seed1 and VAP seed0; no renormalization.
            expected=x['V']+(1 if x['stage']=='raw' else 2)+.123
            assert abs(x['S_LC_same']-expected)<1e-12,x
        out=root/'scan'
        main([str(root),'--raw-root',str(raw_root),'--output',str(out)])
        for name in ('correlation_scan.csv','lowest_energy_scan.csv','correlation_vs_V.png',
                     'correlation_branches_vs_V.png'):
            assert (out/name).stat().st_size>0
        print('PASS: two V, two branches, original values unchanged and moved sources matched')


if __name__=='__main__':
    test_scan()
