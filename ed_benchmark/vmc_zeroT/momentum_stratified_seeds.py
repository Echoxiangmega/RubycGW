"""Number-conserving random determinant starts with exact total crystal momentum.

No pairing-order source is added. A determinant is represented by its rank-N
antisymmetric matrix; correlated VMC may subsequently vary the full Pfaffian.
When the target is not compatible with the 72-cell translation constraint,
select a genuinely unrestricted raw start rather than assigning it zero support.
"""
from fractions import Fraction
import numpy as np
from periodic72_ansatz import RANDOM_PATTERN
from vmc_ansatz import one_body_seed_hamiltonian

BACKGROUNDS=('lc_opposite','lc_opposite','ps_co_even','normal',
             'lc_opposite','ps_co_odd','lc_same','lc_opposite')

def residue(q,n):
    return tuple(np.rint(np.asarray(q)*n).astype(int)%n)

def target_plan(g,seed):
    m=RANDOM_PATTERN.fullmatch(seed)
    if not m:return None
    n=len(g.reps); keys={residue(q,n) for q in g.permitted_momenta()}
    # One representative per exact TR pair. Put Gamma, the actual M points,
    # and K first, then cover all remaining physical momenta before repeating.
    reps={min(q,tuple((-np.asarray(q))%n)) for q in keys}
    priority=[(0,0),(0,.5),(.5,0),(.5,.5),(1/3,1/3)]
    first=[residue(q,n) for q in priority if np.allclose(np.asarray(residue(q,n))/n,q,atol=1e-10)]
    ordered=list(dict.fromkeys([k for k in first if k in reps]+sorted(reps)))
    i=int(m[1]); q=ordered[i%len(ordered)]
    # On later cycles rotate backgrounds, rather than repeatedly sampling
    # the same order around a given momentum. Both chiralities are randomized.
    background=BACKGROUNDS[(i+i//len(ordered))%len(BACKGROUNDS)]
    target=np.asarray(q,dtype=float)/n
    supercell=np.array([[2,2],[-2,4]])
    compatible=np.allclose(supercell.T@target,np.rint(supercell.T@target),atol=1e-10)
    return dict(index=i,target_momentum=','.join(str(Fraction(int(x),n)) for x in q),
                target_q=target.tolist(),background=background,
                compatible_periodic72=bool(compatible),tr_distinct_momenta=len(ordered))

def _choose_units(units, scores, labels, keys, wanted, count, n):
    """Exact minimum-cost distinct-unit selection at fixed particle count/Q."""
    lookup={q:i for i,q in enumerate(keys)}
    dp=np.full((count+1,len(keys)),np.inf);dp[0,lookup[(0,0)]]=0.
    trace=[]
    for unit in units:
        mom=tuple(np.sum(labels[list(unit)],axis=0)%n)
        prev=np.array([lookup[tuple((np.asarray(k)-mom)%n)] for k in keys])
        cost=float(np.sum(scores[list(unit)]))
        cand=dp[:-1,prev]+cost
        take=np.zeros_like(dp,dtype=bool);take[1:]=cand<dp[1:]
        dp[1:]=np.minimum(dp[1:],cand)
        trace.append((take,prev))
    q=lookup[wanted];num=count
    if not np.isfinite(dp[num,q]):return None
    chosen=[]
    for i in range(len(units)-1,-1,-1):
        take,prev=trace[i]
        if take[num,q]:
            chosen.append(units[i]);q=prev[q];num-=1
    if num or q!=lookup[(0,0)]:raise RuntimeError('Momentum-constrained shell backtracking failed')
    return chosen[::-1]

def initialize(trial,plan,amplitude,random_amplitude,rng_seed,periodic=None):
    g,nf=trial.g,trial.nf;n=len(g.reps);rng=np.random.default_rng(rng_seed)
    if trial.ansatz=='pfaffian' and nf%2:raise ValueError('Momentum-stratified Pfaffian starts require even Nf')
    if trial.ansatz=='slater' and periodic is not None:raise ValueError('Slater starts use the full orbital chart')
    q=np.asarray(g.permitted_momenta());keys=[residue(k,n) for k in q]
    labels=np.repeat(np.asarray(keys),6,axis=0)
    bg=plan['background'];strength=float(amplitude)*rng.uniform(.7,1.5)*rng.choice([-1.,1.])
    h=one_body_seed_hamiltonian(g,bg if bg.startswith('lc') else 'normal',strength,trial.star)
    if bg.startswith('ps_co'):
        angle=rng.uniform(0,2*np.pi);pat=np.cos(angle+2*np.pi*np.arange(3)/3)
        h.flat[::g.Ns+1]+=strength*np.tile(np.r_[pat,pat if bg.endswith('even') else -pat],n)
    # Small random primitive-cell onsite field, no artificial finite-q texture.
    # Preserves translation exactly, avoids accidental band-shell degeneracies.
    noise=rng.normal(size=6);noise-=noise.mean()
    scale=abs(float(g.t['t']))
    h.flat[::g.Ns+1]+=0.025*scale*random_amplitude*np.tile(noise,n)
    orb=[];eps=[]
    reps=np.asarray(g.reps)
    for k in q:
        u=(np.exp(2j*np.pi*(reps@k))[:,None,None]*np.eye(6)[None,:,:]/np.sqrt(n)).reshape(g.Ns,6)
        e,v=np.linalg.eigh(u.conj().T@h@u);orb.append(u@v);eps.extend(e)
    U=np.column_stack(orb);eps=np.asarray(eps)
    # Check this is really a momentum-diagonal auxiliary Hamiltonian.
    if np.linalg.norm(h@U-U*eps)>1e-9*max(1.,np.linalg.norm(h)):
        raise ValueError('Random auxiliary Hamiltonian is not primitive-translation invariant')
    wanted=residue(plan['target_q'],n)
    chosen=None
    for attempt in range(24):
        scores=eps+rng.normal(size=len(eps))*max(.01,.10*random_amplitude)*scale
        if periodic is None:
            units=[(i,) for i in range(len(eps))]
            chosen=_choose_units(units,scores,labels,keys,wanted,nf,n)
            if chosen is not None:
                ids=[u[0] for u in chosen]
                if trial.ansatz=='pfaffian':chosen=list(zip(ids[::2],ids[1::2]))
        else:
            # Pair whole orbitals in conjugate 72-cell momentum blocks.
            # In self-inverse blocks occupancy is necessarily even; this is
            # the exact invariant-F constraint, not a physical exclusion.
            S=np.array([[2,2],[-2,4]])
            k72=(labels@S)%n;groups={}
            for i,k in enumerate(k72):groups.setdefault(tuple(k),[]).append(i)
            units=[]
            for k,ids in sorted(groups.items()):
                km=tuple((-np.asarray(k))%n)
                if k>km:continue
                ids=sorted(ids,key=lambda i:scores[i])
                if k==km:
                    units.extend(zip(ids[::2],ids[1::2]))
                else:
                    other=sorted(groups[km],key=lambda i:scores[i]);units.extend(zip(ids,other))
            chosen=_choose_units(units,scores,labels,keys,wanted,nf//2,n)
        if chosen is not None:break
    if chosen is None:
        # Target momentum is physical but not represented by this invariant
        # pair-product chart. Caller can use unrestricted initialization.
        raise ValueError('Requested total momentum unreachable in invariant pair chart')
    ids=np.asarray(chosen).ravel()
    if len(set(ids))!=nf or tuple(labels[ids].sum(0)%n)!=wanted:
        raise RuntimeError('Wrong selected determinant particle count or momentum')
    Q=U[:,ids]
    F=Q[:,::2]@Q[:,1::2].T-Q[:,1::2]@Q[:,::2].T if trial.ansatz=='pfaffian' else None
    if trial.ansatz=='slater':tp=trial.pack(Q)
    elif periodic is not None:
        tp=periodic.pack(F);back=periodic.unpack(tp)[0]
        if not np.allclose(back,F,atol=1e-10,rtol=1e-10):
            raise RuntimeError('Momentum determinant incompatible with invariant pair chart')
    else:tp=trial.pack(F)
    # Explicit translation character test in the occupied subspace: the
    # amplitude at x+a is exp(2πi Q·a) times the amplitude at x.
    for a in [(1,0),(0,1)]:
        trans=g.translate(a);overlap=Q.conj().T@Q[trans]
        phase=np.exp(2j*np.pi*np.dot(plan['target_q'],a))
        if np.linalg.norm(Q[trans]-Q@overlap)>1e-8 or abs(np.linalg.det(overlap)-phase)>1e-8:
            raise RuntimeError('Initial determinant translation character mismatch')
    diagnostics=dict(plan,background_amplitude=strength,initial_energy_sum=float(eps[ids].sum()),
        bare_min_energy_sum=float(np.sort(eps)[:nf].sum()),initial_occupations_per_k=np.bincount(ids//6,minlength=n).tolist(),
        initial_q_verified=True,restricted_periodic72=periodic is not None,
        no_pairing_source=True,attempt=attempt)
    return tp,diagnostics
