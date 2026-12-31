"""Exact finite-population check for conditional PSD removal subsets.

Each root contributes the average of its own min(r,M) distinct occupied
sources, including zero when M=0. Pooling all removal rows globally would
incorrectly reweight roots with different occupied-bond counts.
"""
import itertools,json
import numpy as np
from pathlib import Path

def main():
    ns,nf=8,4;rng=np.random.default_rng(5219)
    occ=list(itertools.combinations(range(ns),nf));res=list(itertools.combinations(range(ns),nf-2))
    look={x:i for i,x in enumerate(res)};lookup={x:i for i,x in enumerate(occ)}
    bonds=[(i,(i+1)%ns) if i%2==0 else ((i+1)%ns,i) for i in range(ns)]
    psi=rng.normal(size=len(occ))+1j*rng.normal(size=len(occ));psi[::11]=0.;psi/=np.linalg.norm(psi)
    probs=abs(psi)**2;V=np.zeros((len(res),len(bonds)),complex);counts=np.zeros(len(occ),int)
    residual={};root_bonds=[]
    for z,x in enumerate(occ):
        ids=[]
        for a,(i,j) in enumerate(bonds):
            if i not in x or j not in x:continue
            y=list(x);k=y.index(i);y.pop(k);l=y.index(j);y.pop(l);sg=(-1)**(k+l)
            ix=look[tuple(y)];V[ix,a]=sg*psi[z];residual[ix,a]=z;ids.append((a,ix))
        counts[z]=len(ids);root_bonds.append(ids)
    G=V.conj().T@V;ev,vec=np.linalg.eigh(G);modes=vec[:,[0,-1]]
    expected=np.einsum('ia,ij,ja->a',modes.conj(),G,modes).real
    values={}
    for z,ids in enumerate(root_bonds):
        vals=[]
        for a,ix in ids:
            w=V[ix].conj();d=sum(abs(w[b])**2/counts[residual[ix,b]] for b in range(len(bonds)) if w[b]!=0)
            # For a projected support root all occupied removal denominators
            # are nonzero; roots with zero probability need not be evaluated.
            if probs[z]>0:vals.append(abs(modes.conj().T@w)**2/d)
        values[z]=np.asarray(vals) if vals else np.empty((0,2))
    rows=[]
    for r in (1,2,3,4):
        means=np.zeros(2);var_ind=np.zeros(2);var_dist=np.zeros(2);root_second=np.zeros(2)
        max_err=0.;max_matrix_err=0.
        for z,L in values.items():
            if probs[z]==0.:continue
            M=len(L)
            if M==0:continue
            k=min(r,M);mu=L.mean(0);popvar=L.var(0)
            subsets=np.array([L[list(ids)].mean(0) for ids in itertools.combinations(range(M),k)])
            mu_sub=subsets.mean(0);var_sub=subsets.var(0)
            ratio=0. if M==1 else (M-k)/(M-1)
            max_err=max(max_err,float(np.max(abs(var_sub-popvar/k*ratio))))
            max_matrix_err=max(max_matrix_err,float(np.max(abs(mu_sub-mu))))
            means+=probs[z]*mu_sub;root_second+=probs[z]*mu**2
            var_ind+=probs[z]*popvar/k;var_dist+=probs[z]*var_sub
        np.testing.assert_allclose(means,expected,atol=2.e-14)
        assert max_err<2.e-14 and max_matrix_err<2.e-14
        rootvar=root_second-means**2
        rows.append(dict(r=r,expected=means.tolist(),root_variance=rootvar.tolist(),
            independent_source_variance=var_ind.tolist(),without_replacement_source_variance=var_dist.tolist(),
            max_conditional_mean_error=max_matrix_err,max_finite_population_variance_error=max_err))
    out=dict(ns=ns,nf=nf,weak_strong_modes=expected.tolist(),m0_probability=float(probs[counts==0].sum()),rows=rows)
    Path('without_replacement_exact.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
