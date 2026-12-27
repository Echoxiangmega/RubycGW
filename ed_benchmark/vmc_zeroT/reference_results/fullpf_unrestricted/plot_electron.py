"""Render matched projections through 192 steps and size comparisons through 160."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def load_runs(folder):
    def read(name):
        return json.loads((folder/name).read_text())

    data = read('electron_matched.json')
    extension = read('electron_216_extension.json')
    energies = read('electron_216_energies.json')
    steps = energies['steps']
    by_branch = {run['seed']: run for run in energies['runs']}
    for run in extension['runs']:
        name = run['seed']
        if (steps!=run['steps'] or run['Ns']!=216 or
                run['source_theta_sha256']!=by_branch[name]['source_theta_sha256']):
            raise ValueError('Mismatch between pairing and energy measurements')
        projections = {}
        for mode in ('K','Gamma'):
            p = run['fixed_modes']['initial_'+mode]
            ref = read(data['modes'][mode]['reference_file'])
            if p['mode_sha256']!=ref['common_mode']['mode_sha256']:
                raise ValueError('Different frozen pair coefficients')
            projections[mode] = p
        data['runs'].append(dict(steps=steps,Ns=216,branch=name,**projections))
    for item in energies['differences']:
        data['energy_differences_216'].append(dict(steps=steps,SE=item['combined_SE'],**item))
    return data

def figure(data,output):
    names=['pair_e_k','pair_e_gamma','lc_opposite']
    color=['#B54B20','#007B85','#49577D']
    labels=['K pair start','Γ pair start','LC start']
    symbols=['o','s','^']
    ink,muted='#172F42','#496272'
    rows=data['runs']
    steps=sorted({row['steps'] for row in rows})
    at={n:i for i,n in enumerate(steps)}
    # Horizontal offsets only separate markers on the same set of samples.
    offsets=[-.13,0,.13]
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,
                         'text.color':ink,'axes.labelcolor':muted,'axes.edgecolor':'#cdd6dc',
                         'xtick.color':muted,'ytick.color':muted,'pdf.fonttype':42}):
        fig,axs=plt.subplots(2,2,figsize=(10.6,7.35))
        fig.subplots_adjust(left=.10,right=.97,bottom=.135,top=.79,wspace=.27,hspace=.58)
        fig.text(.044,.936,'Energy competition and pairing at electron doping',fontsize=16,weight='bold')
        fig.text(.044,.892,'Ruby lattice    ·    n = 13/36    ·    V = 4    ·    Matched bare shell    ·    Independent measurements',
                 color=muted,fontsize=10.5)
        handles=[Line2D([],[],color=c,linestyle='none',marker=m,markersize=6,label=l)
                 for c,m,l in zip(color,symbols,labels)]
        fig.legend(handles=handles,ncol=3,frameon=False,loc='upper right',
                   bbox_to_anchor=(.976,.881),handlelength=1,columnspacing=1.6)
        def panel(ax,title,ylabel,xticks,xlabel):
            ax.set_title(title,loc='left',weight='bold',size=11,pad=10)
            ax.spines[['top','left','right']].set_visible(False)
            ax.tick_params(axis='both',length=0,pad=5)
            ax.grid(axis='y',color='#E0E7ED',linewidth=.8)
            ax.set_axisbelow(True)
            ax.axhline(0,color='#8FA3AF',lw=.9)
            ax.set_xlim(-.45,len(xticks)-.55)
            ax.set_xticks(range(len(xticks)),xticks)
            ax.set_xlabel(xlabel,labelpad=6)
            ax.set_ylabel(ylabel,labelpad=6)
        def point(ax,x,y,se,i,fill='full'):
            return ax.errorbar(x,1000*y,yerr=1000*se,marker=symbols[i],linestyle='none',
                     ms=5.5,color=color[i],capsize=3,elinewidth=1.4,capthick=1.15,
                     markerfacecolor='white' if fill=='open' else color[i])
        a,b,c,d=axs.ravel()
        panel(a,'A   Energy relative to LC start, 216 sites',r'$10^3\,\Delta E/(N_s t)$',steps,'SR steps')
        for row in data['energy_differences_216']:
            if row['second']!='lc_opposite':
                continue
            i=names.index(row['first'])
            point(a,at[row['steps']]+(2*i-1)*.065,row['first_minus_second'],row['SE'],i)
        for ax,mode,title in [(b,'K','B   Fixed K mode, 216 sites'),(c,'Gamma','C   Fixed Γ mode, 216 sites')]:
            panel(ax,title,r'$10^3\,C_{\rm far}$',steps,'SR steps')
            for row in rows:
                if row['Ns']==216:
                    i=names.index(row['branch'])
                    point(ax,at[row['steps']]+offsets[i],row[mode]['far'],row[mode]['far_error'],i)
        sizes=sorted({row['Ns'] for row in rows})
        panel(d,'D   Fixed K mode from the K pair start',r'$10^3\,C_{\rm far}$',sizes,'Sites')
        order=sorted({r['steps'] for r in rows if r['Ns']!=216})
        legend=[]
        for idx,step in enumerate(order):
            fill='open' if idx==0 else 'full'
            for row in rows:
                if row['steps']==step and row['branch']=='pair_e_k':
                    shift=(idx-(len(order)-1)/2)*.17
                    obj=point(d,sizes.index(row['Ns'])+shift,row['K']['far'],row['K']['far_error'],0,fill)
            legend.append(obj)
        d.legend(legend,[str(x)+' steps' for x in order],loc='best',fontsize=9,frameon=True,
                 edgecolor='none',borderpad=.25,handlelength=1,framealpha=.94)
        fig.text(.045,.04,'Bars show one chain standard error. The 24-step pilot used a separate schedule and omitted the Γ run.',
                 color=muted,fontsize=9.4)
        fig.savefig(output,dpi=150,facecolor='white')
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    opts=parser.parse_args()
    if opts.output.exists() or opts.output.suffix.lower() not in ('.png','.pdf','.svg'):
        parser.error('Supply an unused .png, .pdf or .svg filename')
    figure(load_runs(Path(__file__).parent),opts.output)
