"""Reproduce comparison.png from the recorded independent-chain and kernel data."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    sizes = [72, 216, 288]
    changes = {(int(x['Ns']),x['lhs']):x for x in rows('changes.csv') if x['rhs']=='raw'}
    timing = {int(x['Ns']):x['steps'] for x in rows('timing.csv') if x['stage']=='gamma'}
    cpu = {(int(x['Ns']),x['kernel']):x for x in rows('cpu.csv')}
    ink, muted = '#142c46', '#486177'
    teal, amber = '#008072', '#b75419'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,
                         'text.color':ink,'xtick.color':muted,'ytick.color':muted,
                         'axes.labelcolor':muted,'axes.titleweight':'bold'})
    fig, (energy, speed) = plt.subplots(1,2,figsize=(11.2,4.85))
    fig.subplots_adjust(left=.083,right=.97,wspace=.39,bottom=.23,top=.74)
    fig.text(.047,.919,'Ruby lattice   /   Recovering translation symmetry',fontsize=17,weight='bold')
    fig.text(.048,.853,r'Spinless   •   $n=13/36$   •   $V/t=4$   •   $t_1/t=-0.5$, $t_2/t=+0.5$'
             '   •   One starting state per size',color=muted,fontsize=11)
    for ax in (energy,speed):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e0e8ed',lw=.85)
        ax.tick_params(length=0,pad=7)
    energy.set_title('Energy change from the saved state',loc='left',pad=13)
    energy.axhline(0,color='#91a7b4',lw=1)
    for i,(stage,label,color,marker) in enumerate([
        ('control','Ordinary SR',ink,'o'),('gamma_before','Γ PAV',amber,'s'),('gamma','Γ VAP',teal,'D')]):
        a = [changes[n,stage] for n in sizes]
        y = np.array([float(r['delta_E_per_site']) for r in a])*1000
        errors = np.array([float(r['combined_chain_error']) for r in a])*1000
        energy.errorbar(np.arange(3)+.17*(i-1),y,errors,label=label,marker=marker,
                        markersize=6,capsize=3,ls='none',color=color,elinewidth=1.6)
    energy.set_ylabel(r'$10^3\,\Delta E/(N_s t)$')
    energy.set_xticks(range(3),[f"{n} sites\n{timing[n]} steps" for n in sizes])
    energy.set_xlim(-.45,2.45)
    energy.legend(loc='upper left',bbox_to_anchor=(-.035,-.245),frameon=False,ncol=3,
                  columnspacing=1,handlelength=1.2)
    speed.set_title('Single-thread kernel speedup',loc='left',pad=13)
    speed.axhline(1,color='#91a7b4',lw=1)
    for i,(n,color) in enumerate(((216,ink),(288,teal))):
        x = np.arange(4)+(i-.5)*.38
        v = [float(cpu[n,k][f]) for k,f in [('five_chains_x16','speedup'),
             ('five_chains_x16','filtered_speedup'),('energy_hops_32','speedup'),
             ('signed_logs_32','speedup')]]
        bars = speed.bar(x,v,.34,color=color,label=f'{n} sites')
        speed.bar_label(bars,fmt='%.2f',fontsize=9,padding=3,color=color)
    speed.set_ylim(0,2.67)
    speed.set_ylabel('Previous / new CPU time')
    speed.set_xticks(range(4),['Raw\nchain','Chain +\nfilter','Hopping\nenergy','Signed\nlog Pf'])
    speed.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.03,-.245),ncol=2)
    fig.savefig(HERE/'comparison.png',dpi=152,facecolor='white')


if __name__ == '__main__':
    main()
