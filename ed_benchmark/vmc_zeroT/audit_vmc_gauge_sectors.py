#!/usr/bin/env python3
"""Exact signed vs plain sector PAV screen from the same unprojected pool.

This read-only audit exposes additional gauge-compensated point irreps for
even spinless particle number. No signed VAP is implied by an audit.
Every signed projector estimate uses the full physical group (or an exact
valid 72-cell translation quotient), including intrinsic nodes in H psi.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from remeasure_vmc_competitors import source,prepare,read
from fullpf_symmetry import Sector,projectors
from fullpf_gauge_symmetry import gauge_sectors,gauge_projectors,signed_quotient,parity_B,ordinary_decomposition
from fullpf_sector_search import enumerate_sectors,chain_estimate
from fullpf_projected import ProjectedPool,_fallback
from slater_periodic_chart import Chart
from fullpf_periodic_projection import periodic_trial,quotient
import run_unrestricted_vmc as r

def compare_screen(t,theta,raw,chart,cfg,V,a):
    sl=t.ansatz=='slater';nf=t.nf;g=t.g
    signed_rows=gauge_sectors(g,nf);plain_rows=enumerate_sectors(g)
    if sl:
        from slater_projected import SlaterSampler,image_energy_logs,evaluate
        chain=SlaterSampler(t,raw,a.seed,a.chains,a.micro,.01,1,a.raw_burn,0.)
    else:
        from fullpf_projected_sampler import ProjectedSampler
        from fullpf_projected import image_energy_logs,evaluate
        chain=ProjectedSampler(t,raw,a.seed,a.chains,a.micro,False,.01,.4,a.raw_burn,1)
    x,logs,stats=chain.draw(theta,a.samples,a.burn,a.thin);pool=ProjectedPool(raw,x,logs)
    rawlog=pool.logs[:,0];N=len(pool.occ);maps={};entries=[]
    rows=[dict(row,projection_kind='plain') for row in plain_rows]+[dict(row,projection_kind='gauge') for row in signed_rows]
    for row in rows:
        gauge=row['projection_kind']=='gauge'
        sec=gauge_projectors(g,row['momentum'],row['point'],nf) if gauge else projectors(g,row['momentum'],row['point'])
        if chart is not None:
            try:
                if gauge:sec=signed_quotient(sec,chart,'slater' if sl else 'pfaffian')
                elif sl:sec=chart.quotient(sec)
                else:sec=quotient(chart,sec)
            except ValueError as e:
                if 'zero by Bloch' not in str(e) and 'incompatible with zero supercell' not in str(e):raise
                entries.append(None);continue
        mask=sec.gauge_mask if gauge else np.zeros(len(sec.coeff),bool)
        entry=[]
        for p,c,s in zip(sec.forward,sec.coeff,mask):
            if abs(c)<1e-15:continue
            key=tuple(p)
            if key not in maps:maps[key]=len(maps)
            entry.append((maps[key],c,s))
        entries.append(entry)
    fw=np.asarray(list(maps),np.int64)
    combined=Sector(fw,np.argsort(fw,axis=1),np.ones(len(fw),complex),False,None,'none',0.)
    W=np.zeros((N,len(rows)),complex);H=np.zeros_like(W);prep=t.prepare(theta)
    for start in range(0,N,64):
        stop=min(start+64,N);occ=pool.occ[start:stop];raw_l=rawlog[start:stop]
        z,el=image_energy_logs(prep,combined,occ,V) if sl else image_energy_logs(prep,combined,occ,V,a.batch)
        ratio=np.exp(z-raw_l[:,None])
        with np.errstate(invalid='ignore'):h=ratio*el
        for i,k in zip(*np.nonzero(~np.isfinite(el))):
            root=combined.inverse[k,occ[i]]
            v,_=_fallback(t,theta,prep,root,z[i,k],1.,raw_l[i].real,V,False)
            h[i,k]=v*np.exp(-1j*raw_l[i].imag)
        if not np.isfinite(ratio).all() or not np.isfinite(h).all():raise ValueError('Nonfinite raw image numerator')
        parity=parity_B(occ)
        for j,entry in enumerate(entries):
            if entry is None:continue
            ids,c,sign=zip(*entry);coef=np.asarray(c);sign=np.asarray(sign,bool)
            if sign.any():
                coeffs=coef[None,:]*np.where(sign[None,:],parity[:,None],1)
                W[start:stop,j]=np.sum(ratio[:,ids]*coeffs,axis=1)
                H[start:stop,j]=np.sum(h[:,ids]*coeffs,axis=1)/g.Ns
            else:
                W[start:stop,j]=ratio[:,ids]@coef;H[start:stop,j]=h[:,ids]@coef/g.Ns
    raw_el=evaluate(t,theta,raw,pool.occ,pool.logs,V)[0]/g.Ns
    nplain=len(plain_rows);checks={}
    for key,slc in (('plain',slice(0,nplain)),('gauge',slice(nplain,None))):
        wr=float(np.max(abs(W[:,slc].sum(1)-1)))
        hr=float(np.max(abs(H[:,slc].sum(1)-raw_el)))
        if wr>1e-7 or hr>1e-7*max(1,float(np.max(abs(raw_el)))):raise ValueError(key+' projector pointwise completeness failed')
        checks[key]=dict(weight_completeness_max=wr,energy_completeness_max=hr)
    W,H=W[pool.index],H[pool.index];out=[]
    for i,row in enumerate(rows):
        info=chain_estimate(W[:,i],H[:,i],a.chains)
        if entries[i] is None:info.update(status='zero_by_supercell',weight=0.,weight_error=0.,pav_E_per_site=None,pav_E_per_site_error=None)
        out.append(dict(row,**info,weight_imag=float(W[:,i].mean().imag),numerator_imag=float(H[:,i].mean().imag)))
    # The precise parent/child identity holds pointwise on the same raw
    # configurations. Jackknife child-gap uses their shared numerator and
    # weight covariance (not independent marginal errors).
    lookup={r['id']:i for i,r in enumerate(rows)}
    wc=W.real.reshape(-1,a.chains,len(rows)).mean(axis=0)
    hc=H.real.reshape(-1,a.chains,len(rows)).mean(axis=0)
    decomposition=[]
    from itertools import combinations
    for parent in ordinary_decomposition(g,nf):
        cids=parent['children']
        if cids is None:
            decomposition.append(parent);continue
        pi=lookup[parent['parent_id']];ci=[lookup[c] for c in cids]
        dw=float(np.max(abs(W[:,pi]-W[:,ci].sum(axis=1))))
        dh=float(np.max(abs(H[:,pi]-H[:,ci].sum(axis=1))))
        if dw>1e-7 or dh>1e-7:raise ValueError('Ordinary/signed branching failed pointwise')
        gaps=[]
        for ii,jj in combinations(ci,2):
            if out[ii]['pav_E_per_site'] is None or out[jj]['pav_E_per_site'] is None:continue
            z=[]
            for i in (ii,jj):
                w=wc[:,i];h=hc[:,i];den=w.sum()-w
                if np.any(den<=0):break
                z.append((h.sum()-h)/den)
            if len(z)!=2:continue
            gap=out[ii]['pav_E_per_site']-out[jj]['pav_E_per_site'];jk=z[0]-z[1]
            err=float(np.sqrt((a.chains-1)/a.chains*np.sum((jk-jk.mean())**2)))
            gaps.append(dict(first=rows[ii]['id'],second=rows[jj]['id'],delta_E_per_site=gap,
                             paired_chain_jackknife_error=err))
        decomposition.append(dict(parent,weight_identity_max=dw,numerator_identity_max=dh,
           child_rows=[dict(id=rows[i]['id'],point=rows[i]['point'],weight=out[i]['weight'],
                            E_per_site=out[i]['pav_E_per_site']) for i in ci],paired_gaps=gaps))
    return dict(samples=a.samples,chains=a.chains,threads=a.threads,Ns=g.Ns,Nf=nf,V=V,ansatz=t.ansatz,
        ordinary_signed_decomposition=decomposition,
        model_raw_energy_per_site=float(pool.weights@raw_el.real),union_spatial_images=len(fw),
        plain_sectors=nplain,gauge_sectors=len(signed_rows),sampler=stats,checks=checks,sectors=out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('--output',type=Path,required=True)
    for k,v in dict(samples=2048,chains=32,threads=3,micro=124,burn=32,raw_burn=32,thin=1,batch=64,seed=2026).items():
        p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    a=p.parse_args()
    if a.samples%a.chains or a.samples<4*a.chains:p.error('Use complete frames')
    s=read(a.source/'summary.json');c=source(dict(run_dir=str(a.source),V=s['V'],E_per_site=s['E_per_site']))
    if c['projection'] is not None:raise ValueError('Gauge audit needs a completed raw state, not already projected')
    t,u,raw,p=prepare(c,a.threads);cfg=read(a.source/'config.json');chart=None
    if c['restricted_chart']:chart=Chart(t,cfg['L1'],cfg['L2'],cfg['bloch_counts'])
    if c['restricted_periodic72']:chart=periodic_trial(t,cfg)
    start=time.perf_counter();result=compare_screen(t,u,raw,chart,cfg,c['model']['V'],a)
    result.update(source=c,seconds=time.perf_counter()-start)
    a.output.mkdir(parents=True,exist_ok=True)
    r.write_json(a.output/'gauge_sector_screen.json',result);r.write_csv(a.output/'gauge_sector_screen.csv',result['sectors'])
    for kind in ('plain','gauge'):
        rows=[x for x in result['sectors'] if x['projection_kind']==kind]
        print(kind,'dominant',max(rows,key=lambda x:x['weight']))
        for rr in sorted([x for x in rows if x.get('pav_E_per_site') is not None],key=lambda x:x['pav_E_per_site'])[:3]:
            print(kind,'resolved',rr['momentum'],rr['point'],rr['weight'],rr['pav_E_per_site'],rr['pav_E_per_site_error'])
    print(json.dumps(dict(seconds=result['seconds'],checks=result['checks'])),flush=True)
if __name__=='__main__':main()
