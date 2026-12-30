"""Optional 72-site Bloch Slater chart with arbitrary supercell character.

Unlike a tied antisymmetric pair matrix, a determinant in fixed Bloch
occupation blocks can carry NONZERO many-body supercell momentum. Reduce
the actual projector by right cosets using that character, not by assuming
the character is trivial. Always release before final full-space VAP.
"""
import numpy as np
from fullpf_symmetry import Sector
from fullpf_periodic_projection import supercell_maps
from slater72_pretrain import Slater72Trial,layout,embedding,seed_slater72

class Chart:
    def __init__(self,full,l1,l2,counts):
        self.full=full
        self.p=Slater72Trial(full.g,full.nf,l1,l2,counts,full.nb>0,
                             getattr(full,'slater_shells',4),star=full.star,kernel_backend='numba')
        if not np.array_equal(self.p.jmats,full.jmats) or not np.array_equal(self.p.bmats,full.bmats):
            raise ValueError('Full and 72-Bloch correlation channel mismatch')
        self.norb,self.nj,self.nb,self.nparam=self.p.norb,self.p.nj,self.p.nb,self.p.nparam
        self.g=full.g;self.nf=full.nf;self.l1=l1;self.l2=l2
        self.counts=list(map(int,counts))
        self.index=np.empty((full.g.Ns,full.nf),np.int64)
        self.factor=np.empty((full.g.Ns,full.nf),complex)
        start=offset=0
        for u,count in zip(self.p.embeddings,self.counts):
            if count:
                self.index[:,start:start+count]=offset+self.p.internal[:,None]*count+np.arange(count)
                self.factor[:,start:start+count]=u[np.arange(full.g.Ns),self.p.internal][:,None]
            start+=count;offset+=72*count
        self.maps=supercell_maps(self.p)
        total=np.asarray(self.counts)@np.asarray(self.p.kgrid)
        self.total_q=np.mod(total,[l1,l2])/[l1,l2]
        self.characters=[]
        # Check individual embedding translation phases against the actual
        # geometry permutations; no assumptions about site indexing.
        for i,h in enumerate(self.maps):
            a,b=divmod(i,l2);shift=np.array([a,b])
            for k,u in zip(self.p.kgrid,self.p.embeddings):
                phase=np.exp(2j*np.pi*np.dot(np.asarray(k)/[l1,l2],shift))
                if not np.allclose(u[h],phase*u,atol=1e-11,rtol=1e-11):
                    raise ValueError('Bloch chart translation convention mismatch')
            for channel in (full.jmats,full.bmats):
                if not np.allclose(channel[:,h[:,None],h[None,:]],channel,atol=1e-12,rtol=0):
                    raise ValueError('Correlator breaks 72-site translation symmetry')
            self.characters.append(np.exp(-2j*np.pi*np.dot(self.total_q,shift)))

    def pack(self,Q,v=None,eta=None):
        theta=self.p.pack(Q,v,eta)
        back=self.p.unpack(theta)[0]
        if not np.allclose(back,Q,atol=1e-10,rtol=1e-10):
            raise ValueError('Orbitals not in requested Bloch blocks')
        return theta

    def lift(self,theta):
        return self.full.pack(*self.p.unpack(theta))

    def restrict(self,theta):
        return self.pack(*self.full.unpack(theta))

    def fold_derivative(self,full_z):
        z=np.zeros(self.norb,complex)
        np.add.at(z,self.index.ravel(),(self.factor*full_z.reshape(self.index.shape)).ravel())
        return z

    def quotient(self,sec):
        if getattr(sec,'gauge_mask',None) is not None:
            from fullpf_gauge_symmetry import signed_quotient
            return signed_quotient(sec,self,'slater')
        lookup={tuple(m):i for i,m in enumerate(sec.forward)}
        H=[(h,char) for h,char in zip(self.maps,self.characters) if tuple(h) in lookup]
        if not H:raise ValueError('Empty subgroup intersection')
        if len(H)==1:return sec
        chosen=[];coeff=[];seen=set()
        for i,m in enumerate(sec.forward):
            if i in seen:continue
            indices=[lookup[tuple(m[h])] for h,_ in H]
            orbit=set(indices)
            if len(orbit)!=len(H) or i not in orbit or seen.intersection(orbit):
                raise ValueError('Non-disjoint Bloch quotient cosets')
            seen.update(orbit)
            terms=sec.coeff[indices]*np.asarray([c for _,c in H])
            c=terms.sum()
            if abs(c)<=64*np.finfo(float).eps*np.sum(abs(terms)):continue
            chosen.append(i);coeff.append(c)
        if len(seen)!=len(sec.coeff):raise ValueError('Incomplete Bloch quotient')
        if not chosen:raise ValueError('Projected sector is zero by Bloch subgroup character')
        return Sector(sec.forward[chosen].copy(),sec.inverse[chosen].copy(),np.asarray(coeff),
                      sec.real,sec.q,sec.point,sec.angle)

def fold_seed(full,l1,l2,theta):
    """Fold primitive Bloch determinant into 72-block order, preserving sign."""
    q,v,eta=full.unpack(theta);sc,ids=layout(full.g,l1,l2)
    grid=[(i,j) for i in range(l1) for j in range(l2)]
    weights=np.array([np.sum(abs(embedding(sc,ids,k,l1,l2).conj().T@q)**2,axis=0) for k in grid])
    group=np.argmax(weights,axis=0)
    if not np.allclose(np.max(weights,axis=0),np.sum(abs(q)**2,axis=0),atol=1e-10,rtol=1e-10):
        raise ValueError('Random determinant columns not individual Bloch orbitals')
    perm=np.argsort(group,kind='stable')
    q=q[:,perm].copy()
    if sum(perm[i]>perm[j] for i in range(len(perm)) for j in range(i+1,len(perm)))%2:q[:,0]*=-1.
    counts=np.bincount(group,minlength=len(grid)).tolist()
    chart=Chart(full,l1,l2,counts)
    return chart,chart.pack(q,v,eta)

def preset_seed(full,l1,l2,seed,amplitude,jitter,random_amplitude,rng_seed):
    q,counts,diag=seed_slater72(full.g,full.nf,l1,l2,seed,amplitude,jitter,random_amplitude,rng_seed)
    chart=Chart(full,l1,l2,counts)
    return chart,chart.pack(q),diag

def release(chart,theta,jitter,seed):
    """Lift exactly, optionally seed only previously excluded orbital blocks."""
    full=chart.full;q,v,eta=chart.p.unpack(theta)
    if jitter and chart.norb<full.norb:
        rng=np.random.default_rng(seed);noise=rng.normal(size=q.shape)+1j*rng.normal(size=q.shape)
        # Project each occupied column onto the complement of its exact
        # supercell block. This does not change already optimized block values.
        allowed=chart.p.unpack(chart.p.pack(noise))[0]
        noise-=allowed
        noise*=jitter*np.linalg.norm(q)/max(np.linalg.norm(noise),1e-300)
        q=q+noise
    return full.pack(q,v,eta)
