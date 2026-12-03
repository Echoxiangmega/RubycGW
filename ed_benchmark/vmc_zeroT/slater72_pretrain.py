"""72-site Bloch Slater pretraining and exact conversion to unrestricted Pf."""
import hashlib
import numpy as np

from unrestricted_ansatz import FullSpaceTrial
from geometry import ring3_supercell_layout
from supercell_ansatz import ring3_periodic_star_formfactor,seed_bloch_blocks
from vmc_ansatz import one_body_seed_hamiltonian
from ruby_did_vmc import hopping_matrix
from quarter_sdw_vmc import local_fields


def branch_seed(base,name):
    digest=hashlib.sha256(f'hybrid72:{base}:{name}'.encode()).digest()
    return int.from_bytes(digest[:4],'little')


def layout(g,l1,l2):
    if g.Ns != 72*l1*l2:raise ValueError('Require Ns=72*L1*L2')
    sc,internal=ring3_supercell_layout(g,2*l1,2*l2)
    return sc//2,(2*(sc[:,0]%2)+sc[:,1]%2)*18+internal


def embedding(sc,internal,k,l1,l2):
    phase=np.exp(2j*np.pi*(sc@(np.asarray(k)/[l1,l2])))/np.sqrt(l1*l2)
    u=np.zeros((len(sc),72),complex)
    u[np.arange(len(sc)),internal]=phase
    return u


def legacy18_lc_same(g,nf,l1,l2,amplitude):
    """Fold the OLD 18-site seed, including its shell choice, without re-solving."""
    old=seed_bloch_blocks(g,nf,2*l1,2*l2,'lc_same',amplitude)
    grid=np.array([(i,j) for i in range(l1) for j in range(l2)])
    # Old integer k labels fold modulo the number of 72-site repeats.
    labels=np.rint(old['kpoints']*[2*l1,2*l2]).astype(int)%[l1,l2]
    offsets=np.r_[0,np.cumsum(old['occupations_per_k'])]
    columns=[];counts=[]
    for k in grid:
        group=[col for block in np.flatnonzero(np.all(labels==k,axis=1))
               for col in range(offsets[block],offsets[block+1])]
        columns.extend(group);counts.append(len(group))
    q=old['Q0_full'][:,columns]
    sc,internal=layout(g,l1,l2)
    offset=0;error=0.
    for k,count in zip(grid,counts):
        u=embedding(sc,internal,k,l1,l2);block=q[:,offset:offset+count]
        error+=float(np.linalg.norm(block-u@(u.conj().T@block))**2);offset+=count
    error=np.sqrt(error)
    if error>1e-9 or sorted(columns)!=list(range(nf)):
        raise ValueError('Legacy 18-site lc_same seed does not fold into the 72-site Bloch layout')
    momentum=np.asarray(counts)@grid%[l1,l2]
    levels=old['one_body_levels'];occupation_energy=float(levels[:nf].sum())
    diagnostic=dict(seed='lc_same',slater_seed_source='lc_same',lc_same_initialization='legacy18',
        occupations_per_k=counts,kgrid=grid.tolist(),total_k_indices=momentum.tolist(),
        total_k_reciprocal_fractions=(momentum/[l1,l2]).tolist(),requested_k_indices=None,
        reference_occupation_energy=occupation_energy,reference_occupation_penalty=0.,
        legacy18_repetitions=[2*l1,2*l2],legacy18_occupations_per_k=old['occupations_per_k'].tolist(),
        legacy18_kpoints=old['kpoints'].tolist(),legacy18_shell_gap=old['shell_gap'],
        legacy18_fold_error=float(error),applied_jitter=0.,
        note='Exact old 18-site lc_same occupied subspace; no extra jitter. Subsequent optimization uses 72-site blocks.')
    return q,counts,diagnostic


def minimum_counts(energies,nf,l1,l2,target):
    """Lowest prefix-occupation energy at fixed N and total Bloch momentum."""
    shape=(nf+1,l1,l2)
    costs=np.full(shape,np.inf);costs[0,0,0]=0.
    choices=[]
    for k,e in energies:
        prefix=np.r_[0.,np.cumsum(e)]
        new=np.full(shape,np.inf);choice=np.full(shape,-1,int)
        for n,x,y in np.argwhere(np.isfinite(costs)):
            for count in range(min(72,nf-n)+1):
                nx,ny=(x+count*k[0])%l1,(y+count*k[1])%l2
                value=costs[n,x,y]+prefix[count]
                if value<new[n+count,nx,ny]:
                    new[n+count,nx,ny]=value;choice[n+count,nx,ny]=count
        costs=new;choices.append(choice)
    x,y=map(int,target)
    if not np.isfinite(costs[nf,x,y]):raise ValueError('Requested Slater momentum is inaccessible at this filling')
    n=nf;counts=[]
    for (k,_),choice in zip(reversed(energies),reversed(choices)):
        count=int(choice[n,x,y]);counts.append(count)
        n-=count;x=(x-count*k[0])%l1;y=(y-count*k[1])%l2
    return list(reversed(counts))


def seed_slater72(g,nf,l1,l2,seed,amplitude=.09,jitter=.01,random_amplitude=.5,
                  rng_seed=2026,random_k_mode='balanced',lc_same_initialization='legacy18'):
    if lc_same_initialization not in ('legacy18','bloch72'):raise ValueError('Unknown lc_same initialization')
    if seed=='lc_same' and lc_same_initialization=='legacy18':
        return legacy18_lc_same(g,nf,l1,l2,amplitude)
    sc,internal=layout(g,l1,l2)
    grid=[(i,j) for i in range(l1) for j in range(l2)]
    rng=np.random.default_rng(rng_seed)
    random=seed.startswith('random')
    # Legacy SC labels are retained for array-index compatibility. Every
    # branch now starts as a determinant and later receives random pairing.
    source='normal' if random or seed.startswith('pf_') else seed
    star=ring3_periodic_star_formfactor(g,2*l1,2*l2)
    if source=='sdw':
        h=hopping_matrix(g,0.)+local_fields(g,amplitude,amplitude,'tetra',1)
    elif source in ('ps_co_even','ps_co_odd'):
        h=hopping_matrix(g,0.)
        pattern=np.r_[[1.,-.5,-.5],(1 if source=='ps_co_even' else -1)*np.array([1.,-.5,-.5])]
        h[np.diag_indices(g.Ns)]+=amplitude*np.tile(pattern,g.num_cells)
    else:h=one_body_seed_hamiltonian(g,source,amplitude,star)
    blocks=[]
    tolerance=1e-9*max(1.,float(np.linalg.norm(h,ord=np.inf)))
    for k in grid:
        u=embedding(sc,internal,k,l1,l2)
        e,v=np.linalg.eigh(u.conj().T@h@u)
        tie=e+rng.uniform(-.1,.1,len(e))*tolerance if random else e.copy()
        order=np.argsort(tie,kind='stable')
        blocks.append((u,e[order],v[:,order],tie[order]))
    target=None
    if random and random_k_mode=='balanced':
        suffix=seed.removeprefix('random_')
        index=int(suffix) if suffix.isdigit() else rng_seed
        target=grid[index%len(grid)]
        counts=minimum_counts([(k,b[3]) for k,b in zip(grid,blocks)],nf,l1,l2,target)
    else:
        # tie arrays in blocks are sorted, so use their local indices.
        selected=sorted((float(b[3][band]),index,band) for index,b in enumerate(blocks)
                        for band in range(72))[:nf]
        counts=np.bincount([x[1] for x in selected],minlength=len(grid)).tolist()
    parts=[]
    for (u,e,v,tie),count in zip(blocks,counts):
        q=v[:,:count].copy()
        strength=np.hypot(random_amplitude,jitter) if random else jitter
        if strength and count:
            # A random occupied-unoccupied perturbation keeps Bloch labels.
            q=np.linalg.qr(q+strength*(rng.normal(size=q.shape)+1j*rng.normal(size=q.shape))/np.sqrt(144))[0]
        parts.append(u@q)
    q=np.column_stack(parts)
    momentum=np.mod(np.asarray(counts)@np.asarray(grid),[l1,l2]).astype(int)
    if target is not None and not np.array_equal(momentum,target):raise AssertionError('Slater momentum allocation failed')
    occupation_energy=sum(float(b[1][:n].sum()) for b,n in zip(blocks,counts))
    unconstrained=sum(sorted(float(e) for b in blocks for e in b[1])[:nf])
    diagnostic=dict(seed=seed,slater_seed_source=source,occupations_per_k=counts,
        lc_same_initialization='bloch72' if seed=='lc_same' else None,
        kgrid=[list(k) for k in grid],total_k_indices=momentum.tolist(),
        total_k_reciprocal_fractions=(momentum/[l1,l2]).tolist(),
        requested_k_indices=None if target is None else list(target),random_k_mode=random_k_mode,
        shell_tie_tolerance=tolerance,reference_occupation_energy=occupation_energy,
        reference_occupation_penalty=occupation_energy-unconstrained,
        note='Reference determinant block counts are fixed during Bloch Slater pretraining; Jastrow/backflow can mix physical block occupations. Full Pf has no orbital block tying.')
    return q,counts,diagnostic


class Slater72Trial(FullSpaceTrial):
    """Train 72 x n_occ(k) complex blocks; no assumption of total K=0."""
    def __init__(self,g,nf,l1,l2,occupations,backflow=True,shells=4,star=None,
                 amplitude_kernel='cached',kernel_backend='auto'):
        super().__init__(g,nf,'slater',backflow,shells,star,amplitude_kernel,kernel_backend)
        self.l1,self.l2=l1,l2
        self.sc,self.internal=layout(g,l1,l2)
        self.kgrid=[(i,j) for i in range(l1) for j in range(l2)]
        self.counts=list(map(int,occupations))
        if len(self.counts)!=len(self.kgrid) or sum(self.counts)!=nf or any(n<0 or n>72 for n in self.counts):
            raise ValueError('Invalid Slater Bloch occupations')
        self.embeddings=[embedding(self.sc,self.internal,k,l1,l2) for k in self.kgrid]
        self.norb=72*nf;self.nparam=2*self.norb+self.nj+2*self.nb

    def pack(self,q,v=None,eta=None):
        blocks=[];start=0
        for u,count in zip(self.embeddings,self.counts):
            blocks.append((u.conj().T@q[:,start:start+count]).ravel());start+=count
        z=np.concatenate(blocks)
        return np.r_[z.real,z.imag,np.zeros(self.nj) if v is None else v,
                     np.zeros(self.nb) if eta is None else np.asarray(eta).real,
                     np.zeros(self.nb) if eta is None else np.asarray(eta).imag].astype(float)

    def unpack(self,theta):
        if len(theta)!=self.nparam:raise ValueError('Wrong Slater72 parameter length')
        z=theta[:self.norb]+1j*theta[self.norb:2*self.norb]
        q=np.empty((self.g.Ns,self.nf),complex);start=offset=0
        for u,count in zip(self.embeddings,self.counts):
            q[:,start:start+count]=u@z[offset:offset+72*count].reshape(72,count)
            start+=count;offset+=72*count
        off=2*self.norb+self.nj
        return q,theta[2*self.norb:off],theta[off:off+self.nb]+1j*theta[off+self.nb:]

    def initialize(self,*args,**kwargs):
        raise ValueError('Slater72 needs the driver-generated initial state and saved Bloch occupations')

    def _chain_derivative(self,c,r,dn,matrix,features,base_factor):
        full=r.swapaxes(1,2)@c
        blocks=[];start=0
        for u,count in zip(self.embeddings,self.counts):
            blocks.append(np.einsum('ia,bic->bac',u,full[:,:,start:start+count]).reshape(len(r),-1))
            start+=count
        z=np.concatenate(blocks,axis=1)
        eta=np.empty((len(r),self.nb),complex)
        for k,b in enumerate(self.bmats):
            dr=b[self._current_occ]*dn[:,None,:]
            eta[:,k]=np.einsum('bij,bij->b',c,dr@matrix)
        return np.concatenate([z,1j*z,features*base_factor[:,None],eta,1j*eta],axis=1)


def convert_to_full_pf(source,theta,target,pairing_jitter=0.,rng_seed=2026):
    """Exact state transfer; an optional single virtual-pair kick follows."""
    matrix,v,eta=source.unpack(theta)
    if source.nf!=target.nf or source.g.Ns!=target.g.Ns:raise ValueError('Source particle number/geometry mismatch')
    if source.jlabels!=target.jlabels or not np.allclose(source.jmats,target.jmats):
        raise ValueError('Cannot transfer different Jastrow channels')
    transferred=np.zeros(target.nb,complex)
    if source.nb:
        if source.blabels!=target.blabels or not np.allclose(source.bmats,target.bmats):
            raise ValueError('Cannot remove or alter source backflow channels')
        transferred=eta.copy()
    if source.ansatz=='slater':
        q,r=np.linalg.qr(matrix)
        if np.min(abs(np.diag(r)))<1e-12*max(1.,np.linalg.norm(r)):
            raise ValueError('Source Slater occupied orbitals are rank deficient')
        j=np.kron(np.eye(source.nf//2),np.array([[0.,1.],[-1.,0.]]))
        f=q@j@q.T
    else:
        q=None;f=matrix.copy()
    exact=target.pack(f,v,transferred)
    audit=dict(source_ansatz=source.ansatz,source_parameters=source.nparam,target_parameters=target.nparam,
        pairing_jitter=pairing_jitter if source.ansatz=='slater' else 0.,pairing_rng_seed=rng_seed,
        relative_pairing_norm=0.)
    if source.ansatz=='slater' and pairing_jitter:
        rng=np.random.default_rng(rng_seed)
        a=rng.normal(size=f.shape)+1j*rng.normal(size=f.shape);a-=a.T.copy()
        virtual=np.eye(target.g.Ns)-q@q.conj().T
        a=virtual@a@virtual.T;a=.5*(a-a.T)
        norm=np.linalg.norm(a)
        if norm<1e-12:raise ValueError('No virtual space available for random pairing')
        a*=pairing_jitter*np.linalg.norm(f)/norm
        f+=a
        audit['relative_pairing_norm']=float(np.linalg.norm(a)/np.linalg.norm(target.unpack(exact)[0]))
    return exact,target.pack(f,v,transferred),audit
