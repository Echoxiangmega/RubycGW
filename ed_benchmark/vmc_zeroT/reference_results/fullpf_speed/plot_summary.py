"""Render the timings and the initial validation energies, without smoothing."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


D = Path(__file__).resolve().parent


def table(name):
    with (D/name).open() as f:
        return list(csv.DictReader(f))


def main():
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                         'axes.edgecolor':'#9ca9b4','text.color':'#142c42',
                         'axes.labelcolor':'#142c42','xtick.color':'#405363',
                         'ytick.color':'#405363','axes.titleweight':'bold'})
    fig,(a,b) = plt.subplots(1,2,figsize=(11.5,4.25),gridspec_kw={'width_ratios':[1.04,1]})
    fig.subplots_adjust(left=.088,right=.978,bottom=.195,top=.858,wspace=.365)
    blue,teal,gray = '#265b92','#00816f','#687988'
    a.set_title('a    Full translation sum at Γ',loc='left',pad=19)
    replay = [row for row in table('replay.csv') if row['kind']=='long']
    for i,r in enumerate(replay):
        for tag,offset,color in [('old',.17,gray),('new',-.17,teal)]:
            seconds = float(r[tag+'_cpu_s'])*1024/int(r['samples'])
            y = 2-i+offset
            a.barh(y,seconds,color=color,height=.275)
            a.text(seconds+4,y,f'{seconds:.1f}',ha='left',va='center',fontsize=9)
    a.set_yticks([2,1,0],[r['Ns']+' sites' for r in replay])
    a.set_xlim(0,275)
    a.set_ylim(-.49,2.87)
    a.set_xticks(np.arange(0,251,50))
    a.legend(handles=[Line2D([],[],color=c,lw=5,label=s) for c,s in
                     [(gray,'803505d5'),(teal,'79cd2510')]],loc='upper right',
             frameon=False,fontsize=9)
    a.grid(axis='x',alpha=.2)
    a.set_axisbelow(True)
    a.set_xlabel('CPU seconds per 1024 samples')
    b.set_title('b    Same starting parameters, 216 sites',loc='left',pad=19)
    data = [r for r in table('training.csv') if r['Ns']=='216']
    for tag,base,color,marker,label in [('off','hole_control',blue,'o','Unprojected SR'),
                                        ('Gamma','hole_gamma',teal,'s','Γ projection + SR')]:
        start = json.loads((D/base/'summary.json').read_text())['before']
        rows = [dict(start,total_seconds=0,steps_completed=0)]+[r for r in data if r['projection']==tag]
        x,y,e = ([float(r[k]) for r in rows] for k in ('total_seconds','E_per_site','chain_error_per_site'))
        b.errorbar(x,y,yerr=e,fmt=marker+'-',color=color,lw=1.55,ms=5,
                   capsize=3,elinewidth=1.2,label=label)
        for j,r in enumerate(rows):
            n = r['steps_completed']
            if n:
                b.annotate(f'{n} steps',(x[j],y[j]),xytext=(-4,11 if j<3 else -18),
                           textcoords='offset points',ha='center',color=color,fontsize=9)
    b.grid(axis='y',alpha=.2)
    b.set_xlim(-20,437)
    b.set_ylim(-.264,-.220)
    b.set_ylabel('Energy per site  ($t$)')
    b.set_xlabel('Additional training time (wall seconds)')
    b.legend(loc='lower left',frameon=False,fontsize=9)
    fig.text(.088,.036,'Sampling + energy, identical trajectories. Burn-in included.',color=gray,fontsize=9)
    fig.text(.570,.036,'Filling 11/36. Error bars show one chain-based standard error.',color=gray,fontsize=9)
    fig.savefig(D/'comparison.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    main()
