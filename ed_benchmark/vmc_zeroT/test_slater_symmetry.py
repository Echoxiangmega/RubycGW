"""Independent determinant tests, including odd N, exact nodes and TR."""
import numpy as np
from pathlib import Path
import tempfile
from unrestricted_ansatz import FullSpaceTrial,primitive_geometry
from fullpf_symmetry import projectors
from fullpf_sector_search import enumerate_sectors,conjugate_sector_pairs
from slater_sector_seeds import roster,plan,shortlist
from momentum_stratified_seeds import initialize
from slater_projected import image_logs,evaluate,SlaterSampler,screen
from fullpf_projected_sampler import coherent_logs
from unrestricted_observables import transition

def direct(t,theta,sec,occ):
    p=t.prepare(theta);z=np.zeros(len(occ),complex)
    for im,c in zip(sec.inverse,sec.coeff):z+=c*np.exp(p.logpsi(im[occ]))
    return z.real.astype(complex) if sec.real else z

def local_direct(t,theta,sec,x,V):
    a=direct(t,theta,sec,x)
    result=np.zeros(len(x),complex)
    n=np.zeros((len(x),t.g.Ns));np.put_along_axis(n,x,1.,axis=1)
    k=n.reshape(len(x),-1,3).sum(-1);result+=V*(k*(k-1)/2).sum(-1)
    for e in t.g.edges:
        for i,j in [(e.i,e.j),(e.j,e.i)]:
            y,sign,ok=transition(x,[('+',i),('-',j)])
            result[ok]+=t.g.t[e.kind]*sign[ok]*direct(t,theta,sec,y[ok])/a[ok]
    return result

def setup(nf=5):
    g=primitive_geometry(2,2,1.,-.5,.5);t=FullSpaceTrial(g,nf,'slater',True,2)
    t.slater_shells=2;t.pf_threads=1
    r=np.random.default_rng(19);theta=t.initialize('normal',.09,.25,24)
    theta[2*t.norb:]+=r.normal(size=t.nparam-2*t.norb)*.023
    x=np.stack([np.sort(r.choice(g.Ns,nf,False)) for _ in range(4)])
    return t,theta,x

def test_energy_derivative():
    for nf in (5,6):
        t,theta,x=setup(nf)
        for sec in (projectors(t.g,'off','none'),projectors(t.g,'gamma','none'),
                    projectors(t.g,'gamma','none',True,.31),projectors(t.g,'1/2,0','none')):
            logs=image_logs(t.prepare(theta),sec,x)
            a=direct(t,theta,sec,x)
            np.testing.assert_allclose(np.exp(coherent_logs(logs,sec)),a,rtol=1e-10,atol=1e-13)
            el,z,j=evaluate(t,theta,sec,x,logs,3.7,True)
            np.testing.assert_allclose(el,local_direct(t,theta,sec,x,3.7),rtol=1e-8,atol=1e-9)
            derivative=np.concatenate([z[:,:t.norb],1j*z[:,:t.norb],j,z[:,t.norb:],1j*z[:,t.norb:]],axis=1)
            if sec.real:derivative=derivative.real
            for i in (0,t.norb+1,2*t.norb,t.nparam-1):
                u=theta.copy();v=theta.copy();u[i]+=1e-6;v[i]-=1e-6
                fd=(direct(t,u,sec,x)-direct(t,v,sec,x))/(2e-6*a)
                np.testing.assert_allclose(derivative[:,i],fd,rtol=4e-5,atol=3e-6)

def test_seed_screen():
    t,theta,x=setup()
    rows=enumerate_sectors(t.g);partners=conjugate_sector_pairs(rows)
    rr=roster(t.g)
    assert len(rr)==len({min(r['id'],partners[r['id']]) for r in rows})
    for i,r in enumerate(rr):
        p=plan(t.g,f'random_{i:04d}')
        u,d=initialize(t,p,.09,.5,i+1)
        assert d['initial_q_verified'] and d['no_pairing_source']
        q=t.unpack(u)[0];phase=np.exp(2j*np.pi*np.dot(p['target_q'],(1,0)))
        np.testing.assert_allclose(np.linalg.det(q.conj().T@q[t.g.translate((1,0))]),phase,atol=1e-9)
    c=SlaterSampler(t,projectors(t.g,'off','none'),2,4,4)
    sc=screen(t,theta,rows,4.,16,c,1,1)
    assert sc['weight_completeness_max']<1e-9 and sc['energy_completeness_max']<1e-8
    p=plan(t.g,'random_0000');select=shortlist(sc['sectors'],2,p)
    assert select[0]['id'] in (p['target_sector_id'],partners[p['target_sector_id']])

def test_nodes():
    # One determinant with disjoint support: projected images contain exact
    # zeros, but Hpsi and tangent at those zeros cannot be discarded.
    t,_,_=setup(2);q=np.zeros((t.g.Ns,2),complex);q[0,0]=1;q[1,1]=1
    theta=t.pack(q);sec=projectors(t.g,'gamma','none');x=np.array([[0,1]])
    logs=image_logs(t.prepare(theta),sec,x)
    assert np.any(~np.isfinite(logs.real))
    e,z,j=evaluate(t,theta,sec,x,logs,4.,True)
    np.testing.assert_allclose(e,local_direct(t,theta,sec,x,4.),atol=1e-9)
    u=theta.copy();v=theta.copy();i=0;u[i]+=1e-6;v[i]-=1e-6
    fd=(direct(t,u,sec,x)-direct(t,v,sec,x))/(2e-6*direct(t,theta,sec,x))
    np.testing.assert_allclose(z[:,i],fd,atol=1e-7)

def test_correlation_identity(tmp_path=None):
    from slater_correlations import measure
    if tmp_path is None:tmp_path=Path(tempfile.mkdtemp(prefix='slater_corr_test_'))
    for nf in (5,6):
        t,theta,x=setup(nf)
        for mom,real in [('gamma',True),('off',False),('1/2,0',False)]:
            sec=projectors(t.g,mom,'none',real,.3 if real else 0.)
            logs=image_logs(t.prepare(theta),sec,x)
            paths={}
            for kind in ('direct','native') if nf%2 else ('direct','native','embedding'):
                path=tmp_path/f"{nf}_{mom.replace('/','_')}_{kind}";path.mkdir(exist_ok=True)
                measure(t,theta,x,logs,sec,path,4,kind);paths[kind]=path
            for kind in paths:
                if kind=='direct':continue
                with np.load(paths['direct']/'correlations.npz') as a,np.load(paths[kind]/'correlations.npz') as b:
                    for k in ('triangle_current_mean','triangle_current_second','pseudospin_mean','pseudospin_second','rho_edge'):
                        np.testing.assert_allclose(a[k],b[k],rtol=1e-7,atol=1e-8)

if __name__=='__main__':
    test_energy_derivative();print('PASS signed determinant/projected local energy/finite-difference derivative')
    test_seed_screen();print('PASS odd-particle seed target and completeness')
    test_nodes();print('PASS projected nodes')
    test_correlation_identity();print('PASS native/direct/embedding coherent correlation matrices')
