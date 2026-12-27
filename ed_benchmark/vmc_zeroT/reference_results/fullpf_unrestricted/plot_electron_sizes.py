"""Plot the independent 160-step high-statistics, fixed-K size controls."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(folder, output):
    record = json.loads((folder/'electron_size_repeat.json').read_text())
    rows = sorted(record['runs'], key=lambda r: r['Ns'])
    ns = np.array([r['Ns'] for r in rows])
    x = np.arange(len(ns))
    modes = [
        ('initial_K', 'Initial K state', '#B54B20', 'o'),
        ('K_far', '96 steps, long distances', '#007B85', 's'),
        ('K_full', '96 steps, all distances', '#49577D', '^'),
    ]
    ink, muted = '#172F42', '#496272'
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'text.color': ink, 'axes.labelcolor': muted, 'pdf.fonttype': 42,
                         'xtick.color': muted, 'ytick.color': muted}):
        fig, axes = plt.subplots(1, 3, figsize=(11.7, 5.15))
        fig.subplots_adjust(left=.065, right=.98, bottom=.24, top=.655, wspace=.29)
        fig.text(.036, .91, 'How the choice of K mode affects the pairing signal',
                 weight='bold', fontsize=16)
        fig.text(.037, .843, 'Ruby lattice    ·    n = 13/36    ·    V = 4    ·    K pair start    ·    160 SR steps    ·    8192 samples per size, 4 origins per sample',
                 color=muted, fontsize=10)
        panels = [
            ('A   Occupation λ', 'm2', ns/6),
            ('B   Per cell  10³ λ / $N_c$', 'm2', 1000),
            ('C   Long distance  10³ C$_{\\rm far}$', 'far', 1000),
        ]
        for ax, (title, field, factor) in zip(axes, panels):
            ax.set_title(title, loc='left', pad=10, weight='bold', size=11)
            ax.spines[['top','left','right']].set_visible(False)
            ax.spines['bottom'].set_color('#CCD6DF')
            ax.tick_params(length=0, pad=5)
            ax.grid(axis='y', color='#E0E7ED', linewidth=.8)
            ax.set_axisbelow(True)
            ax.axhline(0, color='#8FA3AF', lw=.9)
            for i, (key, label, color, marker) in enumerate(modes):
                data = [row['fixed_modes'][key] for row in rows]
                assert len({r['mode_sha256'] for r in data})==1
                values, errors = [np.array([r[item] for r in data])*factor
                                  for item in (field,field+'_error')]
                ax.errorbar(x+(i-1)*.17, values, yerr=errors, color=color, marker=marker,
                            linestyle='none', ms=5.7, elinewidth=1.3, capsize=3, label=label)
            ax.set_xlim(-.48,len(ns)-.52)
            ax.set_xticks(x, ns)
            ax.set_xlabel('Sites', labelpad=5)
            ax.margins(y=.13)
        axes[0].set_ylim(0,1.06)
        axes[0].axhline(1.,color='#8FA3AF',lw=.85,ls='--')
        axes[1].set_ylim(bottom=0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=3, frameon=False, loc='upper center',
                   bbox_to_anchor=(.515,.805), handlelength=1.3, columnspacing=2.4)
        fig.text(.037,.053,'One chain standard error. Each mode is frozen across sizes. The dashed line marks the Slater bound. Optimization is incomplete.',
                 color=muted, fontsize=9.4)
        fig.savefig(output,dpi=150,facecolor='white')
        plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() not in ('.png','.pdf','.svg'):
        parser.error('Supply an unused .png, .pdf or .svg filename')
    plot(Path(__file__).parent,args.output)
