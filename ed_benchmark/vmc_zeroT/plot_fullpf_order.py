#!/usr/bin/env python3
"""Plot a saved analyze_fullpf_order.py JSON report, without refitting the data."""
import argparse
import json
from pathlib import Path
import numpy as np


def plot(report,output,subtitle=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator,ScalarFormatter
    rows=sorted(report['points'],key=lambda p:p['ns'])
    if not rows:
        raise ValueError('Empty scaling report')
    n=len(rows)
    x=np.arange(n)
    ns=[p['ns'] for p in rows]
    if len(set(ns))!=n:
        raise ValueError('A scaling screen requires distinct system sizes')
    if 'frozen_mixed_mode_sha256' in report:
        kind='Fixed multi-Q profile'
    elif 'common_mode' in report:
        kind='Shared single-Q profile'
    else:
        kind='Separate mode selection at each size'
    caption=subtitle or '  ·  '.join((kind,'n = '+rows[0]['filling'],'V = '+str(rows[0]['model'][3])))
    ink,muted,blue,red='#152F42','#456173','#006F83','#BB4B29'
    with plt.rc_context({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,
                         'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
                         'axes.edgecolor':'#BCCAD2','axes.linewidth':.8,'pdf.fonttype':42}):
        fig,axes=plt.subplots(1,3,figsize=(max(10.8,n*1.55),4.25))
        fig.subplots_adjust(left=.07,right=.978,bottom=.24,top=.67,wspace=.43)
        fig.text(.035,.91,'Pair correlations on finite Ruby lattices',fontsize=16,weight='bold')
        fig.text(.035,.843,caption,fontsize=10.5,color=muted)
        panels=[('eigenvalue','Pair mode occupation',r'$\lambda$'),
                ('m2','Weight per primitive cell',r'$\lambda / N_c$'),
                ('far','Long-distance correlation',r'$C_{\rm far}$')]
        handles={}
        for ax,(key,title,label) in zip(axes,panels):
            ax.set_title(title,loc='left',fontsize=11,weight='bold',pad=11)
            ax.set_axisbelow(True)
            ax.spines[['top','right','left']].set_visible(False)
            ax.grid(axis='y',color='#E2EAF0',lw=.8)
            ax.tick_params(axis='both',length=0,pad=5)
            ax.axhline(0,color='#94AAB7',lw=.85)
            ax.set_xticks(x,ns)
            ax.set_xlim(-.5,n-.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            fmt=ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((-4,4))
            ax.yaxis.set_major_formatter(fmt)
            ax.set_xlabel('Sites',labelpad=7)
            ax.set_ylabel(label,labelpad=3)
            has_vertex=key!='eigenvalue' and any(r.get('sc_vertex_'+key+'_cv') is not None for r in rows)
            for connected in ([False,True] if has_vertex else [False]):
                field='sc_vertex_'+key+'_cv' if connected else key
                err=field+('_error' if connected else '_se')
                ok=[i for i,r in enumerate(rows) if r.get(field) is not None and r.get(err) is not None]
                if not ok:
                    continue
                offset=(.065 if connected else -.065) if has_vertex else 0.
                name='Vertex' if connected else 'Full'
                handles[name]=ax.errorbar(x[ok]+offset,[rows[i][field] for i in ok],
                     yerr=[rows[i][err] for i in ok],fmt='s' if connected else 'o',
                     markersize=5,color=red if connected else blue,capsize=3,elinewidth=1.5,
                     capthick=1.2,linestyle='none')
            if not ax.has_data() or not any(r.get(key) is not None and r.get(key+'_se') is not None for r in rows):
                ax.text(.5,.6,'No independent estimate',ha='center',transform=ax.transAxes,color=muted)
        if handles:
            fig.legend(handles.values(),handles.keys(),loc='lower left',bbox_to_anchor=(.025,.014),
                       ncol=len(handles),frameon=False,handlelength=1.2,columnspacing=1.6)
        fig.text(.973,.067,'One standard error across chains. Finite-size data only.',
                 fontsize=9,color=muted,ha='right')
        output=Path(output)
        output.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(output,dpi=160,facecolor='white')
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('--output',required=True,type=Path,help='New PNG, SVG or PDF path')
    parser.add_argument('--subtitle')
    args=parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() not in ('.png','.svg','.pdf'):
        parser.error('Supply an unused .png, .svg or .pdf path')
    plot(json.loads(args.report.read_text()),args.output,args.subtitle)


if __name__=='__main__':
    main()
