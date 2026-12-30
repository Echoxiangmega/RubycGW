"""Exact nonzero-supercell-character Slater quotient and tangent regressions."""
import numpy as np
from run_slater_symmetry_vscan import parser,make
from slater_sector_seeds import plan
from momentum_stratified_seeds import initialize
from slater_periodic_chart import fold_seed
from fullpf_sector_search import enumerate_sectors
from fullpf_symmetry import projectors
from slater_projected import image_logs,evaluate,screen,SlaterSampler
from fullpf_projected_sampler import coherent_logs

def chart_setup(l1,l2,nf,seed):
    a=parser().parse_args(['--L1',str(l1),'--L2',str(l2),'--nf',str(nf)])
    t,_=make(a,seed,4.);p=plan(t.g,seed);th,d=initialize(t,p,.09,.5,2026)
    chart,tp=fold_seed(t,l1,l2,th)
    x=np.stack([np.sort(np.random.default_rng(j+14).choice(t.g.Ns,t.nf,False)) for j in range(3)])
    np.testing.assert_allclose(np.exp(t.logpsi(x,chart.lift(tp))-t.logpsi(x,th)),1.,rtol=1e-8,atol=1e-8)
    tp+=np.random.default_rng(39).normal(size=len(tp))*.01
    return t,chart,tp,p,x

def test_all_cosets():
    for seed in ('random_0000','random_0005'):
        t,chart,tp,p,x=chart_setup(2,1,44,seed);prep=t.prepare(chart.lift(tp))
        if seed.endswith('0005'):assert np.any(chart.total_q!=0)
        zeros=0
        for r in enumerate_sectors(t.g):
            s=projectors(t.g,r['momentum'],r['point'])
            al=image_logs(prep,s,x);scale=al.real.max(axis=1)
            ref=np.exp(al-scale[:,None])@s.coeff
            try:s2=chart.quotient(s)
            except ValueError as e:
                if 'zero by Bloch' not in str(e):raise
                np.testing.assert_allclose(ref,0.,atol=1e-8);zeros+=1;continue
            z=np.exp(image_logs(prep,s2,x)-scale[:,None])@s2.coeff
            np.testing.assert_allclose(z,ref,rtol=1e-8,atol=1e-8)
        assert zeros>0

def test_gradient_and_screen():
    for l1,l2,nf,seed in [(2,1,44,'random_0005'),(2,2,88,'random_0005')]:
        t,chart,tp,p,_=chart_setup(l1,l2,nf,seed);q=chart.lift(tp)
        s=projectors(t.g,p['target_momentum'],'none');s2=chart.quotient(s)
        x,logs,_=SlaterSampler(t,s2,23,4,2).draw(q,4,1,1)
        el,z,j=evaluate(t,q,s,x,image_logs(t.prepare(q),s,x),4.,True)
        el2,z2,j2=evaluate(t,q,s2,x,logs,4.,True,chart=chart)
        np.testing.assert_allclose(el,el2,rtol=1e-8,atol=1e-8)
        zz=np.stack([chart.fold_derivative(a[:t.norb]) for a in z])
        np.testing.assert_allclose(zz,z2[:,:chart.norb],rtol=1e-8,atol=1e-8)
        np.testing.assert_allclose(z[:,t.norb:],z2[:,chart.norb:],rtol=1e-8,atol=1e-8)
        np.testing.assert_allclose(j,j2,rtol=1e-8,atol=1e-8)
        assert len(s.coeff)//len(s2.coeff)==l1*l2
        print(t.g.Ns,'images',len(s.coeff),len(s2.coeff),'nparam',t.nparam,chart.nparam,
              'gradient max error',np.max(abs(zz-z2[:,:chart.norb])))
        if l2==1:
            rows=enumerate_sectors(t.g);ident=projectors(t.g,'off','none')
            data=screen(t,q,rows,4.,16,SlaterSampler(t,ident,1,4,3),1,1,chart)
            assert data['weight_completeness_max']<1e-8 and data['energy_completeness_max']<1e-8

if __name__=='__main__':
    test_all_cosets();test_gradient_and_screen()
    print('PASS Bloch quotient with nonzero character and folded Slater tangent')
