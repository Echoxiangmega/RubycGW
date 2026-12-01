"""TR-even in-plane charge pseudospins in the effective-model physical frame.

Use the full microscopic density vertices, including charge fluctuations:
Ax=(2,-1,-1), Ay=(0,-sqrt(3),sqrt(3)); Bx=Ax, By=-Ay.
Their E-doublet projections are Pauli matrices (no factor 1/2).
"""
from __future__ import annotations
import numpy as np


def charge_pseudospin_vertices(g):
    vertices = np.zeros((2*g.num_cells,2,g.Ns))
    for cell in range(g.num_cells):
        for sub in range(2):
            sites = slice(6*cell+3*sub,6*cell+3*sub+3)
            vertices[2*cell+sub,0,sites] = [2.,-1.,-1.]
            vertices[2*cell+sub,1,sites] = np.array([0.,-np.sqrt(3),np.sqrt(3)])*(1 if sub==0 else -1)
    return vertices


def measure_charge_pseudospin(g,density,nn,out,progress=None):
    from run_unrestricted_vmc import write_csv
    nc,nt = g.num_cells,2*g.num_cells
    vertices = charge_pseudospin_vertices(g)
    flat = vertices.reshape(nt*2,g.Ns)
    mean = (flat@density).reshape(nt,2)
    second = flat@nn@flat.T
    connected = second-np.outer(mean.ravel(),mean.ravel())
    qmesh = np.asarray(g.permitted_momenta())
    mats,cmats,modes,rows = [],[],[],[]
    for iq,q in enumerate(qmesh):
        phase = np.exp(-2j*np.pi*(np.asarray(g.reps)@q))/np.sqrt(nc)
        # Columns: Ax,Ay,Bx,By; same sqrt(Ncell) normalization as effective ED.
        coeff = np.einsum('c,csai->icsa',phase,vertices.reshape(nc,2,2,g.Ns)).reshape(g.Ns,nc,4).sum(axis=1)
        matrix = coeff.conj().T@nn@coeff
        m = coeff.T@density
        matrix = .5*(matrix+matrix.conj().T)
        cmatrix = matrix-np.outer(m.conj(),m)
        cmatrix = .5*(cmatrix+cmatrix.conj().T)
        vals,vecs = np.linalg.eigh(matrix)
        row = dict(q1=float(q[0]),q2=float(q[1]),
            CO_ps_xy_lambda_max=float(vals[-1]),CO_ps_xy_over_Ntriangle=float(vals[-1]/nt),
            CO_ps_xy_connected_over_Ntriangle=float(np.linalg.eigvalsh(cmatrix)[-1]/nt))
        for name,sign in (('even',1),('odd',-1)):
            projection = np.vstack([np.eye(2),sign*np.eye(2)])/np.sqrt(2)
            block = projection.T@matrix@projection/nt
            cblock = projection.T@cmatrix@projection/nt
            row[f'CO_ps_{name}_xy'] = float(np.linalg.eigvalsh(block)[-1])
            row[f'CO_ps_{name}_xy_connected'] = float(np.linalg.eigvalsh(cblock)[-1])
            for axis,label in enumerate('xy'):
                row[f'CO_ps_{name}_{label}'] = float(block[axis,axis].real)
        mats.append(matrix); cmats.append(cmatrix); modes.append(vecs[:,-1]); rows.append(row)
        if progress: progress(iq+1,len(qmesh),'density pseudospin CO: full Ax/Ay/Bx/By matrix')
    peak = max(rows,key=lambda r:r['CO_ps_xy_over_Ntriangle'])
    summary = dict(CO_ps_xy_qmax=peak['CO_ps_xy_over_Ntriangle'],
        CO_ps_xy_q1=peak['q1'],CO_ps_xy_q2=peak['q2'],
        CO_ps_xy_connected_qmax=max(r['CO_ps_xy_connected_over_Ntriangle'] for r in rows),
        CO_ps_frame='physical E doublet: Bx=Ax, By=-Ay; full density vertices, no projection of charge fluctuations',
        CO_ps_normalization='O_sub,axis(q)=sum_R exp(-iqR) tau_R/sqrt(Ncell); reported intensities divided by Ntriangle')
    for name in ('even','odd'):
        best = max(rows,key=lambda r:r[f'CO_ps_{name}_xy'])
        summary.update({f'CO_ps_{name}_xy_qmax':best[f'CO_ps_{name}_xy'],
            f'CO_ps_{name}_xy_q1':best['q1'],f'CO_ps_{name}_xy_q2':best['q2']})
        for axis in range(2):
            label = 'xy'[axis]
            summary[f'CO_ps_{name}_{label}_mean'] = float((mean[0::2,axis]+(1 if name=='even' else -1)*mean[1::2,axis]).sum()/nt)
    write_csv(out/'pseudospin_co_map.csv',[dict(cell=c,sublattice=sub,
        tau_x=float(mean[2*c+sub,0]),tau_y=float(mean[2*c+sub,1])) for c in range(nc) for sub in range(2)])
    write_csv(out/'pseudospin_co_structure.csv',rows)
    np.savez_compressed(out/'pseudospin_co_correlations.npz',mean=mean,second=second,
        connected=connected,q=qmesh,structure=np.asarray(mats),structure_connected=np.asarray(cmats),
        leading_mode=np.asarray(modes),component_order=np.array(['Ax','Ay','Bx','By']),
        reps=g.reps,normalization=np.array('sqrt_Ncell Fourier operators; divide structure by Ntriangle for intensive order'))
    plot_charge_pseudospin(g,mean,rows,out)
    return summary


def plot_charge_pseudospin(g,mean,rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    centers = g.positions.reshape(-1,3,2).mean(axis=1)
    fig,axes = plt.subplots(1,2,figsize=(12,5))
    magnitude = np.linalg.norm(mean,axis=1)
    axes[0].quiver(centers[:,0],centers[:,1],mean[:,0],mean[:,1],magnitude,
        cmap='viridis',angles='xy',scale_units='xy',scale=max(magnitude.max(),1e-12),width=.005)
    axes[0].scatter(centers[:,0],centers[:,1],s=5,c='.65')
    axes[0].set(aspect='equal',xlabel='x',ylabel='y',title='Physical in-plane charge pseudospin')
    for key,label in [('CO_ps_xy_over_Ntriangle','full xy maximum'),
                      ('CO_ps_even_xy','even xy'),('CO_ps_odd_xy','odd xy')]:
        axes[1].plot([r[key] for r in rows],'o-',ms=3,label=label)
    axes[1].set(xlabel='Allowed primitive momentum index',ylabel='Structure factor / Ntriangle',title='In-plane CO correlations')
    axes[1].legend(); axes[1].grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out/'pseudospin_co.png',dpi=170); plt.close(fig)
