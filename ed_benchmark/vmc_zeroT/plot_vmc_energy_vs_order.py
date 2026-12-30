#!/usr/bin/env python3
"""Portable raw / observed VAP / fully symmetry-resolved energy-order plot.

Only the CSV is read. Strict winners come from the explicitly validated
companion strict_full_symmetry_per_seed.csv, never inferred from a label.
"""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LC="competition_LC_opposite_intertriangle_qmax"
CO="competition_CO_full_intertriangle_qmax"

def number(v):
    try:
        z=float(v);return z if np.isfinite(z) else None
    except (TypeError,ValueError):return None

def read(path):
    out=[]
    with Path(path).open(newline='') as f:
        for r in csv.DictReader(f):
            V=number(r.get('V'));E=number(r.get('E_per_site'))
            if V is None or E is None:continue
            seed=r.get('seed') or r.get('branch') or ''
            stage=(r.get('stage') or r.get('level') or '').lower()
            err=number(r.get('E_per_site_error'))
            if err is None:err=number(r.get('chain_error_per_site'))
            if err is None:err=number(r.get('block_error_per_site'))
            count=number(r.get('observable_samples'))
            if count is None:count=number(r.get('order_stage_samples'))
            out.append(dict(r,V=V,E_per_site=E,seed=seed,raw=stage=='raw' or stage=='unrestricted',
                            plot_error=err,plot_samples=count))
    return out

def model(rows):
    fields=('geometry','Ns','Nf','L1','L2','t','t1','t2','backflow','jastrow_shells')
    result=[]
    for k in fields:
        vals={number(r.get(k)) if number(r.get(k)) is not None else r.get(k)
              for r in rows if r.get(k) not in (None,'','None')}
        if len(vals)>1:raise ValueError(f'Mixed physical models in CSV ({k}); split them before plotting')
        result.append(next(iter(vals),None))
    return tuple(result)

def choose(rows):
    b={}
    for r in rows:
        k=(r['V'],r['seed'],r['raw'])
        if k not in b or r['E_per_site']<b[k]['E_per_site']:b[k]=r
    return list(b.values())

def make_plot(rows,strict,output,vs,highlight,x,y):
    md=model(rows+strict);scale=abs(md[5]) if md and isinstance(md[5],(float,int)) and md[5] else 1.
    chosen=choose(rows);strict=choose(strict);labels=[('LC opposite' if x==LC else x),('CO full' if y==CO else y)]
    height=max(3.8,3.8*len(vs));fig,axs=plt.subplots(len(vs),2,figsize=(12,height),squeeze=False)
    def highlight_color(j,name):
        return '#c0392b' if name=='lc_opposite' else '#26834b' if name=='ps_co_even' else plt.get_cmap('tab10')((j+3)%10)
    for i,V in enumerate(vs):
        r=[z for z in chosen if np.isclose(z['V'],V,rtol=0,atol=1e-9)]
        st=[z for z in strict if np.isclose(z['V'],V,rtol=0,atol=1e-9) and not z['raw']]
        if not r and not st:
            for ax in axs[i]:ax.text(.5,.5,'No completed states',transform=ax.transAxes,ha='center')
            continue
        m=min(z['E_per_site'] for z in [*r,*st]);obs=min(r,key=lambda z:z['E_per_site']) if r else None
        win=min(st,key=lambda z:z['E_per_site']) if st else None
        for ax,key,label in zip(axs[i],(x,y),labels):
            def pts(z):
                q=number(z.get(key))
                return None if q is None else (q,1000*(z['E_per_site']-m)/scale)
            for z in r:
                p=pts(z)
                if p is None:continue
                clr='.55' if z['raw'] else '#2b77bc'
                ax.errorbar(*p,yerr=None if z['plot_error'] is None else 1000*z['plot_error']/scale,
                            fmt='o',ms=6,color=clr,mfc='none' if z['raw'] else clr,alpha=.7)
            for z in st:
                p=pts(z)
                if p is not None:ax.scatter(*p,marker='s',s=36,facecolor='none',edgecolor='#7026a0',linewidth=.9)
            for j,name in enumerate(highlight):
                raw=next((z for z in r if z['seed']==name and z['raw']),None)
                vap=next((z for z in r if z['seed']==name and not z['raw']),None)
                p0=None if raw is None else pts(raw);p1=None if vap is None else pts(vap)
                color=highlight_color(j,name)
                if p0 is not None and p1 is not None:ax.annotate('',p1,p0,arrowprops=dict(arrowstyle='->',color=color,lw=1.3))
                if p1 is not None:ax.scatter(*p1,s=55,c=[color],marker='D',zorder=4)
            same=bool(obs is not None and win is not None and obs.get('run_dir') and obs['run_dir']==win.get('run_dir'))
            if obs is not None and pts(obs) is not None:ax.scatter(*pts(obs),marker='*',s=170,c='goldenrod',edgecolors='#7026a0' if same else 'black',linewidth=1.8 if same else 1.,zorder=6)
            if win is not None and pts(win) is not None and not same:ax.scatter(*pts(win),marker='P',s=135,facecolor='none',edgecolor='#7026a0',linewidth=1.6,zorder=7)
            ax.axhline(0,color='.6',lw=.65);ax.grid(alpha=.16)
            ax.set(xlabel=f'{label} (intertriangle)',ylabel=r'$(E-E_{min})/N$ [$10^{-3}t$]',
                   title=f'V/|t|={V/scale:g} | raw {sum(z["raw"] for z in r)}, VAP {sum(not z["raw"] for z in r)}, strict {len(st)}')
    handles=[Line2D([],[],marker='o',ls='',color='.55',mfc='none',label='Raw'),
             Line2D([],[],marker='o',ls='',color='#2b77bc',label='Best observed VAP/seed'),
             Line2D([],[],marker='s',ls='',color='#7026a0',mfc='none',label='Fully symmetry-resolved/seed'),
             Line2D([],[],marker='*',ls='',color='goldenrod',markeredgecolor='black',label='Lowest observed',markersize=11),
             Line2D([],[],marker='P',ls='',color='#7026a0',mfc='none',label='Lowest strict result',markersize=9)]
    for j,name in enumerate(highlight):handles.append(Line2D([],[],marker='D',ls='',color=highlight_color(j,name),label=name))
    handles.append(Line2D([],[],marker='*',ls='',color='goldenrod',markeredgecolor='#7026a0',markeredgewidth=1.6,label='Same observed/strict',markersize=10))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1-.22/height),ncol=min(4,len(handles)),fontsize=9)
    title=(f'{int(md[1]) if isinstance(md[1],(float,int)) else md[1]} sites | Nf={int(md[2]) if isinstance(md[2],(float,int)) else md[2]}' if md[1] is not None and md[2] is not None else 'VMC energy vs normalized correlations')
    fig.suptitle(title,y=1-.025/height)
    fig.tight_layout(rect=[0,0,1,1-.85/height])
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=180,bbox_inches='tight');plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path);p.add_argument('--strict-csv',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--V',nargs='+',type=float)
    p.add_argument('--highlight',nargs='*',default=['lc_opposite','ps_co_even'])
    p.add_argument('--min-samples',type=int,default=0)
    p.add_argument('--x-order',default=LC);p.add_argument('--y-order',default=CO)
    a=p.parse_args()
    if a.x_order==a.y_order:p.error('Choose distinct observables')
    rows=read(a.csv);strict_path=a.strict_csv or a.csv.parent/'strict_full_symmetry_per_seed.csv'
    strict=read(strict_path) if strict_path.exists() else []
    if a.min_samples:
        rows=[r for r in rows if (r['plot_samples'] or 0)>=a.min_samples]
        strict=[r for r in strict if (r['plot_samples'] or 0)>=a.min_samples]
    if not rows and not strict:p.error('No completed states in CSV')
    vs=a.V or sorted({r['V'] for r in rows+strict})
    make_plot(rows,strict,a.output or a.csv.parent/'energy_vs_order_all_V.png',vs,a.highlight,a.x_order,a.y_order)
if __name__=='__main__':main()
