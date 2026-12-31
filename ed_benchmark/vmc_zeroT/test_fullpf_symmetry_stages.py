"""Deterministic test for both selection modes and TR admissibility."""
import tempfile
from pathlib import Path
import json
import hashlib
import numpy as np
from collect_fullpf_symmetry_stages import load_manifest,select,main
from run_fullpf_symmetry_stages import resolved,plan
from geometry import make_ring3_supercell


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj))


def state(root,model,seed,theta,E,projection=None,source=None,steps=0):
    root.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256(theta.tobytes()).hexdigest()
    cfg=dict(**model,seed=seed,ansatz='pfaffian',trial_kind='fullpf_only' if projection is None else 'fullpf_vap')
    if projection is not None: cfg.update(projection=projection,source_theta_sha256=source)
    write(root/'config.json',cfg)
    write(root/'summary.json',dict(**model,final_parameter_sha256=sha,steps_completed=steps,
        E_per_site=E,S_LC_opposite=float(theta[0]),CO_ps_xy_qmax=float(theta[1])))
    np.savez(root/'final_params.npz',theta=theta)
    return sha


def test_paths():
    g=make_ring3_supercell(1,1,1.,-.5,.5)
    options=resolved(dict(translation_steps=0,point_steps=0,tr_steps=1))
    stages=plan(g,options)
    assert [s['level'] for s in stages]==['translation','point','time_reversal']
    assert stages[-1]['projection']['time_reversal']
    try:
        plan(g,resolved(dict(momentum='K',point='none',tr=True)))
    except ValueError as e:
        assert 'Time reversal' in str(e)
    else:
        raise AssertionError('single K and TR must not be silently imposed together')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for V in (3.,4.):
            model=dict(geometry='ring3',L1=1,L2=1,Ns=18,Nf=2,t=1.,t1=-.5,t2=.5,
                       V=V,backflow='bond',jastrow_shells=4)
            for seed,energies in [('A',[-5,-3,-5,-3]),('B',[-4,-5,-4,-5])]:
                branch=root/f'V{V}_{seed}'
                raw=branch/'raw'
                theta=np.array([V,0. if seed=='A' else 1.])
                sha=state(raw,model,seed,theta,energies[0])
                records=[dict(level='raw',index=0,run_dir=str(raw),measurement_dir=str(raw),
                              parameter_sha256=sha,parent_parameter_sha256=None,projection=None,is_final=False)]
                raw_sha=sha
                for i,s in enumerate(stages,1):
                    dest=branch/s['level']; theta=np.array([V+i,.1*i+(0 if seed=='A' else 1.)])
                    parent=sha;sha=state(dest,model,seed,theta,energies[i],s['projection'],parent,s['steps'])
                    order=branch/(s['level']+'_order')
                    write(order/'summary.json',dict(source_theta_sha256=sha,S_LC_opposite=float(theta[0]),
                                                   CO_ps_xy_qmax=float(theta[1])))
                    records.append(dict(level=s['level'],index=i,run_dir=str(dest),measurement_dir=str(order),
                        parameter_sha256=sha,parent_parameter_sha256=parent,projection=s['projection'],is_final=s['is_final']))
                write(branch/'symmetry_stages.json',dict(raw_dir=str(raw),raw_parameter_sha256=raw_sha,
                    plan=stages,records=records,complete=True))
        ws=[load_manifest(root/f'V4.0_{s}'/'symmetry_stages.json') for s in ('A','B')]
        winners,fixed,counts,gaps,chosen=select(ws)
        assert [r['seed'] for r in winners]==['A','B','A','B']
        assert [r['seed'] for r in fixed]==['B']*4
        assert counts==[2]*4
        main([str(root),'--x-order','LC_opposite','--y-order','CO'])
        for V in (3,4):
            out=root/'scan'/'symmetry_paths'/f'V_{V}'
            for fn in ('lowest_each_symmetry_LC_CO.png','final_winner_seed_LC_CO.png','symmetry_trajectory.csv'):
                assert (out/fn).stat().st_size>0
        # Tampering with the parent hash cannot silently become a different seed.
        bad=root/'V4.0_B'/'symmetry_stages.json'
        data=json.loads(bad.read_text());data['records'][2]['parent_parameter_sha256']='bad'
        write(bad,data)
        try:
            load_manifest(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Broken source hash accepted')
        print('PASS: stage-wise seed switching, fixed final seed, two V, TR incompatibility, hash validation')


def test_strict_sector_ancestry():
    from collect_fullpf_symmetry_stages import sector_candidates,select_global
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);folder=root/'sector_search'/'g001';raw=root/'raw'
        q=[0.,.5];point='sg_A1';rows=[]
        for kind,level,E,tr,sha in [('raw','raw',-.32,False,'r'),('complex','sector_vap',-.36,False,'c'),('real','time_reversal',-.35,True,'t')]:
            path=raw if kind=='raw' else folder/kind
            path.mkdir(parents=True)
            write(path/'config.json',dict(projection=None if kind=='raw' else dict(q=q,point=point,time_reversal=tr,phase=0.)))
            rows.append(dict(level=level,run_dir=str(path),measurement_dir=str(path),raw_dir=str(raw),parameter_sha256=sha,
                E_per_site=E,seed='LC',sector=point,E_per_site_error=.001))
        outcomes=[dict(state=r['run_dir'],measurement=r['measurement_dir'],E_per_site=r['E_per_site']) for r in rows[1:]]
        write(folder/'sector_result.json',dict(complete=True,best=outcomes[0],results=outcomes,best_full_symmetry=outcomes[1],
             spec=dict(raw=str(raw),raw_sha='r',sector=dict(q=q,point=point,real_sector=True))))
        w=[dict(kind='all_sector_vap',complete=True,path=str(folder/'symmetry_stages.json'),rows=rows[:2]),
           dict(kind='all_sector_vap',complete=True,path=str(folder/'tr_trajectory_0'/'symmetry_stages.json'),rows=rows)]
        warnings=[]
        obs=sector_candidates(w,warnings);strict=sector_candidates(w,warnings,strict=True)
        assert not warnings and obs[0]['best']['run_dir']==str(folder/'complex') and strict[0]['best']['run_dir']==str(folder/'real')
        _,fixed,_,_,_=select_global(strict)
        assert [r['level'] if r else None for r in fixed]==['raw','sector_vap','time_reversal',None,'time_reversal']
    print('PASS strict winner follows actual real sibling even when complex observed energy is lower')

if __name__=='__main__':
    test_paths()
    test_strict_sector_ancestry()
