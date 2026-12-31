"""Paired chain bootstrap and nested independent removal variance."""
import json,argparse
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from fullpf_order import layout,distances,spectrum

def stats(x,y,cost,seed=200):
    n=len(x);rng=np.random.default_rng(seed);ids=rng.integers(n,size=(20000,n));xx=x[ids];yy=y[ids]
    vx=xx.var(1,ddof=1);vy=yy.var(1,ddof=1);ok=(vx>0)&(vy>0);speed=cost*vx[ok]/vy[ok]
    loo=[cost*np.delete(x,i).var(ddof=1)/np.delete(y,i).var(ddof=1) for i in range(n) if np.delete(y,i).var(ddof=1)>0]
    return dict(paired_delta=float((y-x).mean()),paired_delta_bootstrap_95=np.quantile((yy-xx).mean(1),[.025,.975]).tolist(),
        equal_SE_CPU_speed=float(cost*x.var(ddof=1)/y.var(ddof=1)),speed_bootstrap_95=np.quantile(speed,[.025,.975]).tolist(),
        speed_leave_one_out_range=[float(min(loo)),float(max(loo))],chains=n)

def main():
    p=argparse.ArgumentParser();p.add_argument('--timing',type=Path,required=True);p.add_argument('--blocks',type=Path,required=True)
    p.add_argument('--repo-benchmark',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=[]
    for info in json.loads(a.timing.read_text()):
        path=a.repo_benchmark/info['source_fixture'];d=json.loads((path/'summary.json').read_text())
        c=source(dict(run_dir=str(path),V=d['V'],E_per_site=d['E_per_site']));t,_,_,_=prepare(c,1);g=t.g
        z=np.load(a.blocks/(info['seed']+'.npz'),allow_pickle=False);split=info.get('holdout_start',info['chains']//2)
        q,_,_,_=spectrum(g);phase=np.exp(2j*np.pi*q@np.asarray(g.reps).T);peak=info['fixed_peak_index']
        v=np.array(info['fixed_mode_real'])+1j*np.array(info['fixed_mode_imag'])
        bonds,_,_=layout(g,'ab');_,far=distances(g,bonds)
        def fix(data):
            tail=np.einsum('i,cdij,j->cd',v.conj(),data[split:],v)*phase[peak]
            return tail.real.sum(1),tail[:,far].real.mean(1)
        old=fix(z['old_pair']);one=fix(z['conditional_1_pair']);two=fix(z['conditional_2_pair'])
        np.testing.assert_array_equal(z['conditional_1_pair_sources'],z['conditional_2_pair_sources'][:,:1])
        np.testing.assert_array_equal(z['conditional_1_rho_sources'],z['conditional_2_rho_sources'])
        cs=info['sampling_cpu'];c0=info['old']['cpu'];c1=info['conditional_1']['cpu'];c2=info['conditional_2']['cpu']
        r=dict(seed=info['seed'],Ns=info['Ns'],Nf=info['Nf'],source_streams_exact=True,conditional_1={},conditional_2={},nested={})
        for i,(name,x,y,w) in enumerate(zip(('lambda','far'),old,one,two)):
            r['conditional_1'][name]=stats(x,y,(cs+c0)/(cs+c1),200+i)
            r['conditional_2'][name]=stats(x,w,(cs+c0)/(cs+c2),300+i)
            second=2*w-y;root=float(np.cov(y,second,ddof=1)[0,1])
            sourcevar=.5*float(y.var(ddof=1)+second.var(ddof=1))-root
            base=cs+2*c1-c2;slope=c2-c1
            opt=float(np.sqrt(sourcevar*base/(root*slope))) if min(root,sourcevar,base,slope)>0 else None
            r['nested'][name]=dict(root_variance_estimate=root,source_variance_estimate=sourcevar,
                cost_base=base,cost_per_extra_removal=slope,inferred_optimum=None if opt is None else max(1.,opt),
                one_to_two=stats(y,w,(cs+c1)/(cs+c2),400+i))
        rows.append(r)
    a.output.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
