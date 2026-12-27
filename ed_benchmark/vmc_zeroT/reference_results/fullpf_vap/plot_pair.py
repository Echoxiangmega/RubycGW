"""Plot held-out measurements of one fixed pairing mode, with no fitted curve."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    with (HERE/'fixed_mode.csv').open() as file:
        data = list(csv.DictReader(file))
    ns = [int(r['Ns']) for r in data]
    q = np.array([[float(r[k]) for k in ('q1','q2')] for r in data])
    if not np.allclose(q,[1/3,5/6]) or ns != [72,216,288]:
        raise ValueError('Expected the recorded common mode on three tori')
    ink, muted = '#142c46', '#486177'
    teal, amber = '#008072', '#b75419'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,'text.color':ink,
                         'xtick.color':muted,'ytick.color':muted,'axes.labelcolor':muted})
    fig, axes = plt.subplots(1,3,figsize=(11.2,4.15))
    fig.subplots_adjust(left=.062,right=.977,wspace=.41,bottom=.22,top=.68)
    fig.text(.043,.91,'One pairing mode across three sizes',fontsize=17,weight='bold')
    fig.text(.044,.822,'Γ-projected states   •   Q = (1/3, 5/6)   •   27 bond coefficients fixed on 72 sites',
             fontsize=11,color=muted)
    focus = [('lambda_fixed','Mode strength',ink,(0,1.20),1),
             ('m2','Strength per primitive cell',teal,(0,.082),1),
             ('far','Long-distance mean  × 10³',amber,(-2.8,2.8),1000)]
    for ax,(key,title,color,limits,factor) in zip(axes,focus):
        ax.set_title(title,loc='left',fontsize=11.7,pad=10,weight='bold')
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e0e8ed',lw=.9)
        ax.tick_params(length=0,pad=7)
        ax.axhline(0,color='#91a7b4',lw=1)
        ax.set_ylim(*limits)
        ax.set_xlim(-.42,2.42)
        ax.set_xticks(range(3),[str(n) for n in ns])
        v = np.array([float(r[key]) for r in data])*factor
        err = np.array([float(r[key+'_error']) for r in data])*factor
        ax.errorbar(np.arange(3),v,err,marker='o',ls='none',color=color,capsize=4,
                    markersize=6,elinewidth=1.8,capthick=1.6)
    fig.text(.044,.049,'Sites on the horizontal axes. Error bars show one standard error from 16 held-out chains.',
             color=muted,fontsize=10)
    fig.savefig(HERE/'pair_scaling.png',dpi=150,facecolor='white')


if __name__=='__main__':
    main()
