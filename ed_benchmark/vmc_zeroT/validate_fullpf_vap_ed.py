"""Small exact Fock-space validation of raw SR, PAV and VAP.

An independent path. Explicit signed Fock maps project the full vector
and its amplitude derivatives, including nodes. The optimized state is
then checked against the production image kernels on sampled rows.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import solve
from scipy.sparse.linalg import eigsh
from unrestricted_ansatz import FullSpaceTrial, ExactProblem
from geometry import make_ring3_supercell
from symmetry_projection import second_quantize_site_map
from fullpf_symmetry import projectors, POINTS
from fullpf_projected import evaluate, image_logs, coherent_logs
from run_unrestricted_vmc import write_csv


def fock_projector(g, problem, sector):
    actions = []
    for p in sector.forward:
        op = second_quantize_site_map(problem.H.states,g.Ns,p)
        rev = np.argsort(op.target_index)
        actions.append((rev,op.fermion_phase[rev]))
    def apply(x):
        out = np.zeros(x.shape,complex)
        for c,(index,phase) in zip(sector.coeff,actions):
            if x.ndim==1:
                out += (c*phase)*x[index]
            else:
                for start in range(0,len(x),512):
                    sl = slice(start,start+512)
                    out[sl] += (c*phase[sl,None])*x[index[sl]]
        return out.real.copy() if sector.real else out
    return apply


def exact_step(problem,t,theta,apply,ground,update=True):
    """Differentiate normalized vectors with the longitudinal part removed."""
    raw = problem.evaluate(t,theta)
    state = apply(raw.psi)
    weight = np.vdot(state,state).real
    if weight<1.e-20:
        raise ValueError('Target projector annihilates this start')
    state /= np.sqrt(weight)
    hpsi = problem.H.operator@state
    energy = float(np.vdot(state,hpsi).real)
    residual = hpsi-energy*state
    stat = dict(weight=weight,E_per_site=energy/t.g.Ns,
                variance_per_site=np.vdot(residual,residual).real/t.g.Ns,
                ground_weight=np.linalg.norm(ground.T.conj()@state)**2)
    if not update:
        return stat,None
    jac = np.empty((len(state),t.nparam),complex)
    for first in range(0,len(state),256):
        sl = slice(first,first+256)
        jac[sl] = t.amplitude_derivatives(problem.occ[sl],theta,raw.psi[sl],raw.logscale)
    deriv = apply(jac)
    del jac
    deriv /= np.sqrt(weight)
    parallel = state.conj()@deriv
    for first in range(0,len(state),256):
        sl = slice(first,first+256)
        deriv[sl] -= state[sl,None]*parallel
    grad = 2*(deriv.T@residual.conj()).real
    metric = (deriv.T.conj()@deriv).real.copy()
    metric.flat[::t.nparam+1] += .05
    direction = solve(metric,grad,assume_a='pos')
    delta = direction*min(.05,.2/max(np.linalg.norm(direction),1.e-20))
    for _ in range(12):
        trial = apply(problem.evaluate(t,theta-delta).psi)
        e = np.vdot(trial,problem.H.operator@trial).real/np.vdot(trial,trial).real
        if e <= energy:
            return stat,theta-delta
        delta *= .5
    return stat,theta


def check(problem,t,theta,sector,apply,v):
    """Check production local energy and gradient against explicit P and H."""
    raw = np.exp(t.logpsi(problem.occ,theta))
    state = apply(raw)
    ids = np.flatnonzero(abs(state)>1.e-6*abs(state).max())
    ids = ids[::max(1,len(ids)//128)][:128]
    x = problem.occ[ids]
    logs = image_logs(t.prepare(theta),sector,x)
    el,z,j = evaluate(t,theta,sector,x,logs,v,True)
    d = np.random.default_rng(301).normal(size=len(theta))
    d /= np.linalg.norm(d)
    k = 2*t.norb
    tangent = z[:,:t.norb]@(d[:t.norb]+1j*d[t.norb:k])+j@d[k:k+t.nj]
    if t.nb:
        tangent += z[:,t.norb:]@(d[k+t.nj:-t.nb]+1j*d[-t.nb:])
    if sector.real:
        tangent = tangent.real
    eps = 1.e-5
    fd = apply((np.exp(t.logpsi(problem.occ,theta+eps*d))-
                np.exp(t.logpsi(problem.occ,theta-eps*d)))/(2*eps))
    def error(a,b):
        return np.linalg.norm(a-b)/max(np.linalg.norm(b),1.e-20)
    result = dict(amplitude_error=error(np.exp(coherent_logs(logs,sector)),state[ids]),
                  hpsi_error=error(el*state[ids],(problem.H.operator@state)[ids]),
                  tangent_error=error(tangent*state[ids],fd[ids]))
    if not all(x<1.e-6 for x in result.values()):
        raise AssertionError(result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--nf',type=int,default=4,choices=[2,4,6])
    p.add_argument('--V',type=float,default=4.)
    p.add_argument('--seed',type=int,default=420)
    p.add_argument('--momentum',default='gamma')
    p.add_argument('--point',choices=POINTS,default='none')
    p.add_argument('--tr',action='store_true')
    p.add_argument('--warm',type=int,default=16)
    p.add_argument('--steps',type=int,default=24)
    a = p.parse_args(argv)
    g = make_ring3_supercell(1,1,1.,-.5,.5)
    problem = ExactProblem(g,a.nf,a.V)
    t = FullSpaceTrial(g,a.nf,backflow=True,kernel_backend='numba')
    t.fused_pf = True
    theta = t.initialize('random_pair',rng_seed=a.seed)
    ev,states = eigsh(problem.H.operator,k=10,which='SA',tol=1.e-11,
                      v0=np.random.default_rng(a.seed).normal(size=len(problem.occ)))
    ground = states[:,ev<ev.min()+1.e-8]
    if ground.shape[1]==len(ev):
        raise ValueError('Enlarge the reference eigenspace')
    rows = []
    sector = projectors(g,a.momentum,a.point,a.tr)
    projection = fock_projector(g,problem,sector)
    for stage,steps,apply in [('raw',a.warm,lambda x:x.copy()),('projected',a.steps,projection)]:
        for i in range(steps+1):
            info,new = exact_step(problem,t,theta,apply,ground,i<steps)
            if info['E_per_site']*g.Ns<ev.min()-1.e-9:
                raise AssertionError('Variational lower bound failed')
            row = dict(stage=stage,step=i,Nf=a.nf,V=a.V,seed=a.seed,
                       ED_per_site=ev.min()/g.Ns,degeneracy=ground.shape[1],
                       momentum=a.momentum,point=a.point,tr=a.tr,**info)
            if stage=='projected' and i in (0,steps):
                row.update(check(problem,t,theta,sector,apply,a.V))
            rows.append(row)
            if new is not None:
                theta = new
            if i in (0,steps):
                print(row,flush=True)
        write_csv(a.output,rows)
    return rows


if __name__=='__main__':
    main()
