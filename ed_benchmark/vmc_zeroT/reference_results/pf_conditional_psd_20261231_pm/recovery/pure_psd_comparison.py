"""Analyze pure PSD rho from saved raw chain blocks vs legacy direct-diag rho."""
import argparse,json
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare
from fullpf_order import layout,distances,spectrum,_fourier
from fullpf_vertex import vertex

def main():
 p=argparse.ArgumentParser();p.add_argument('--timing',type=Path,required=True);p.add_argument('--blocks',type=Path,required=True)
 p.add_argument('--repo-benchmark',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 rows=[]
 for info in json.loads(a.timing.read_text()):
    path=a.repo_benchmark/info['source_fixture'];d=json.load(open(path/'summary.json'));c=source(dict(run_dir=str(path),V=d['V'],E_per_site=d['E_per_site']))
    t,_,_,_=prepare(c,1);g=t.g;nc=g.num_cells;q,_,_,_=spectrum(g);phases=np.exp(2j*np.pi*q@np.asarray(g.reps).T)
    bonds,dr,_=layout(g,'ab');_,far=distances(g,bonds);z=np.load(a.blocks/(info['seed']+'.npz'));x=z['x']
    chains=info['chains'];split=info.get('holdout_start',chains//2);v=np.array(info['fixed_mode_real'])+1j*np.array(info['fixed_mode_imag'])
    pk=info['fixed_peak_index'];origin=g.reduce((0,0))[0]
    def direct(rho,spatial):
        rho=rho.copy();spatial=spatial.copy()
        for i in range(chains):
            roots=x[i::chains];np.fill_diagonal(rho[i,origin],np.bincount((roots%6).ravel(),minlength=6)/(len(roots)*nc))
            spatial[i]=.5*(spatial[i]+spatial[i].conj().T)
            np.fill_diagonal(spatial[i],np.bincount(roots.ravel(),minlength=g.Ns)/len(roots))
        return rho,spatial
    def nk(rho):
        r=np.array([_fourier(phases,a) for a in rho[split:]])
        return np.trace(r,axis1=-2,axis2=-1).real
    oldrho,oldsp=direct(z['old_rho'],z['old_spatial']);oldnk=nk(oldrho)
    oldse=oldnk.std(0,ddof=1)/np.sqrt(len(oldnk))
    rec=dict(seed=info['seed'],Ns=info['Ns'],Nf=t.nf,samples=info['samples'],heldout=chains-split)
    for name in ('conditional_1','conditional_2'):
        pair=z[name+'_pair'];rho=z[name+'_rho'];sp=z[name+'_spatial']
        n=nk(rho);np.testing.assert_allclose(n.sum(1),t.nf,atol=1e-8,rtol=0.)
        tail=np.einsum('i,cdij,j->cd',v.conj(),pair[split:],v)*phases[pk]
        vv,_,_=vertex(sp[split:],bonds,dr,v,phases[pk],tail,far)
        se=n.std(0,ddof=1)/np.sqrt(len(n));dn=n-oldnk
        ev=np.linalg.eigvalsh(sp[split:].mean(0));assert ev[0]>-1e-9
        rdirect,sdirect=direct(rho,sp);ndirect=nk(rdirect)
        rec[name]=dict(pure_nk_RMS_SE_ratio=float(np.linalg.norm(se)/np.linalg.norm(oldse)),
            direct_nk_RMS_SE_ratio=float(np.linalg.norm(ndirect.std(0,ddof=1)/np.sqrt(len(n)))/np.linalg.norm(oldse)),
            pure_max_paired_nk_z=float(np.max(abs(dn.mean(0))/np.maximum(dn.std(0,ddof=1)/np.sqrt(len(dn)),1.e-12))),
            pure_nk_sum=float(n.sum(1).mean()),mean_spatial_min_eigenvalue=float(ev[0]),mean_spatial_max_eigenvalue=float(ev[-1]),
            pure_vertex_far=float(vv['sc_vertex_far_cv']),pure_vertex_far_SE=float(vv['sc_vertex_far_cv_error']),
            direct_vertex_far=info[name]['wick_vertex']['sc_vertex_far_cv'],direct_vertex_far_SE=info[name]['wick_vertex']['sc_vertex_far_cv_error'])
    rows.append(rec)
 a.output.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
