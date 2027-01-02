"""One-invocation file identity cache must not weaken ancestry checks."""
import hashlib,os,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from collect_fullpf_vap_scan import digest,collect
from test_collect_fullpf_vap_scan import write

def sha(theta):return hashlib.sha256(theta.tobytes()).hexdigest()

def test_expected_hash_and_file_identity(tmp_path):
    p=tmp_path/'final_params.npz';a=np.arange(128,dtype=float);b=a+1
    np.savez(p,theta=a);expected={'final_parameter_sha256':sha(a)}
    cache={}
    with patch('collect_fullpf_vap_scan.np.load',wraps=np.load) as load:
        assert digest(tmp_path,expected,True,cache)==sha(a)
        assert digest(tmp_path,expected,True,cache)==sha(a)
        assert digest(tmp_path,{'final_parameter_sha256':'invalid'},True,cache) is None
        assert load.call_count==1
        # Tamper without changing size or the visible modification time.
        stat=p.stat();np.savez(p,theta=b)
        os.utime(p,ns=(stat.st_atime_ns,stat.st_mtime_ns))
        assert digest(tmp_path,expected,True,cache) is None
        assert digest(tmp_path,{'final_parameter_sha256':sha(b)},True,cache)==sha(b)
        assert load.call_count==2
        q=tmp_path/'new.npz';np.savez(q,theta=a);q.replace(p)
        assert digest(tmp_path,expected,True,cache)==sha(a)
        assert load.call_count==3

def test_mutated_during_read_rejected(tmp_path,monkeypatch):
    p=tmp_path/'final_params.npz';a=np.arange(128,dtype=float);np.savez(p,theta=a)
    real_load=np.load
    class Mutating:
        def __enter__(self):
            with real_load(p,allow_pickle=False) as data:x=data['theta'].copy()
            np.savez(p,theta=x+1)
            return {'theta':x}
        def __exit__(self,*_):return False
    monkeypatch.setattr('collect_fullpf_vap_scan.np.load',lambda *args,**kw:Mutating())
    cache={}
    assert digest(tmp_path,{'final_parameter_sha256':sha(a)},True,cache) is None
    assert not cache

def test_cached_collect_matches_uncached(tmp_path):
    root=tmp_path/'scan';raw=root/'raw'
    model=dict(geometry='fullpf72',L1=2,L2=2,Ns=288,Nf=88,nf=88,t=1.,t1=-.5,t2=.5,
        backflow='bond',jastrow_shells=4,V=4.)
    p=dict(q=[0.,0.],point='lg_A1',time_reversal=True,phase=0.,images=144)
    a=np.linspace(0,1,82671);h=sha(a)
    old=dict(**model,seed='LC',trial_kind='fullpf_only')
    write(raw,old,dict(**old,final_parameter_sha256=h,E_per_site=-.3,S_LC_same=.01),a)
    for i in range(32):
        theta=a+i+1;hp=sha(theta);run=root/f'branch{i}'/'target'
        c=dict(**model,seed='LC',trial_kind='fullpf_vap',projection=p,
               source_run=str(raw),source_theta_sha256=h,source_projection=None)
        write(run,c,dict(**model,final_parameter_sha256=hp,steps_completed=4,
                         projection=p,E_per_site=-.3+i*.001),theta)
        c=dict(**model,seed='LC',trial_kind='fullpf_vap_measurement',projection=p,
               source_run=str(run),source_theta_sha256=hp)
        write(run.parent/'order',c,dict(**model,source_theta_sha256=hp,
                    S_LC_same=.01,S_LC_opposite=.2,observable_samples=32))
    with patch('collect_fullpf_vap_scan.np.load',wraps=np.load) as f:
        baseline=collect(root,digest_cache=False);n0=f.call_count
        f.reset_mock()
        cached=collect(root,digest_cache=True);n1=f.call_count
    assert baseline==cached and len(cached[0])==33 and not cached[1]
    assert n0==64 and n1==33,(n0,n1)
