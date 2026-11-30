"""Cached exact determinant/Pfaffian ratios with local density backflow.

The physical single-hop ratio includes its Fock sign. Work in the unsorted
replacement basis: sorting the occupied orbitals cancels that same sign.
Only rows changed by the moved particle and its backflow neighbours enter
the small matrix update. No cutoff of F or backflow approximation is used.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class HopUpdate:
    roots: np.ndarray
    target: np.ndarray
    ratio: np.ndarray
    jdelta: np.ndarray
    safe: np.ndarray
    e: np.ndarray
    d: np.ndarray
    u: np.ndarray
    small: np.ndarray


class RootCache:
    def __init__(self,prepared,occ,logpf):
        self.p,self.logpf = prepared,logpf
        self.pf = prepared.trial.ansatz == 'pfaffian'
        self.occ = np.asarray(occ,int).copy()
        n,nf = self.occ.shape
        self.a = np.empty((n,nf,nf),complex)
        self.inv = np.empty_like(self.a)
        self.logs = np.empty(n,complex)
        self.safe = np.zeros(n,bool)
        self.accepted = np.zeros(n,int)
        self.fallback_count = 0
        self.ratio_count = 0
        self.rebuild_count = 0
        self.rebuild(np.arange(n))

    def rebuild(self,roots):
        roots = np.asarray(roots,int)
        if not len(roots):return
        a = self.p.matrix_rows(self.occ[roots])
        self.a[roots] = a
        self.logs[roots] = self.p.matrix_logs(a)+self.p.jastrow(self.occ[roots])
        for k,r in enumerate(roots):
            self.safe[r] = False
            self.inv[r].fill(0)
            try:
                inv = np.linalg.inv(a[k])
                residual = np.max(abs(a[k]@inv-np.eye(a.shape[-1])))
                condition = np.linalg.norm(a[k],np.inf)*np.linalg.norm(inv,np.inf)
                if (np.isfinite(self.logs[r].real) and np.all(np.isfinite(inv))
                        and residual < 1e-8 and condition < 1e10):
                    self.inv[r] = inv
                    self.safe[r] = True
            except np.linalg.LinAlgError:
                pass
        self.rebuild_count += len(roots)

    def _full_ratios(self,roots,target):
        # target is deliberately unsorted; its permutation sign is the
        # physical hopping sign relative to the sorted ket/root.
        return np.exp(self.p.logpsi(target)-self.logs[roots])

    def propose(self,roots,src,dst):
        roots,src,dst = (np.asarray(x,int) for x in (roots,src,dst))
        occ = self.occ[roots]
        if not len(roots):raise ValueError('Empty hop proposal batch')
        source = occ == src[:,None]
        if not np.all(source.sum(axis=1)==1) or np.any(occ == dst[:,None]):
            raise ValueError('A hop must remove an occupied site and add an empty site')
        target = occ.copy()
        target[np.arange(len(roots)),np.argmax(source,axis=1)] = dst
        changed = source.copy()
        if self.p.has_backflow:
            changed |= ((self.p.bmatrix[occ,src[:,None]] != 0)
                        | (self.p.bmatrix[occ,dst[:,None]] != 0))
        counts = changed.sum(axis=1)
        rank = int(counts.max())
        select = np.zeros((len(roots),rank),int)
        valid = np.arange(rank)[None,:] < counts[:,None]
        for b in range(len(roots)):
            select[b,:counts[b]] = np.flatnonzero(changed[b])
        delta = self.p.matrix_rows(target,select)-self.a[roots[:,None],select]
        delta *= valid[:,:,None]
        if self.pf:
            # Delta A = E D - D.T E.T. On the selected-selected block D
            # must contain half the skew change, to avoid double counting.
            block = delta[np.arange(len(roots))[:,None,None],np.arange(rank)[None,:,None],select[:,None,:]].copy()
            b,i,j = np.nonzero(valid[:,:,None] & valid[:,None,:])
            delta[b,i,select[b,j]] = .25*(block[b,i,j]-block[b,j,i])
        e = np.zeros((len(roots),occ.shape[1],rank),complex)
        b,k = np.nonzero(valid)
        e[b,select[b,k],k] = 1.
        inverse = self.inv[roots]
        if rank == 1:
            column = inverse[np.arange(len(roots))[:,None],np.arange(occ.shape[1])[None,:],select[:,0,None]]
            base_ratio = 1+np.einsum('bi,bi->b',delta[:,0,:],column)
            if self.pf:
                u = np.concatenate([e,delta.swapaxes(1,2)],axis=2)
                small = np.zeros((len(roots),2,2),complex)
                small[:,0,1] = -base_ratio;small[:,1,0] = base_ratio
            else:
                u = e;small = base_ratio[:,None,None].copy()
            ratio = base_ratio.copy()
        elif self.pf:
            u = np.concatenate([e,delta.swapaxes(1,2)],axis=2)
            # Pf(A+U J U.T)/Pf(A) = Pf(-J+U.T A^-1 U)/Pf(-J).
            jmat = np.block([[np.zeros((rank,rank)),np.eye(rank)],
                            [-np.eye(rank),np.zeros((rank,rank))]])
            small = -jmat+u.swapaxes(1,2)@inverse@u
            small = .5*(small-small.swapaxes(1,2))
            denominator = (-1.)**(rank*(rank+1)//2)
            ratio = denominator*np.exp(self.logpf(small))
        else:
            u = e
            small = np.eye(rank)+delta@inverse@e
            sign,logabs = np.linalg.slogdet(small)
            ratio = sign*np.exp(logabs)
        jdelta = self.p.hop_jastrow_delta(occ,src,dst)
        ratio *= np.exp(jdelta)
        safe = self.safe[roots] & np.isfinite(ratio)
        # Huge small-update entries arise near an ill-conditioned root.
        # The root guard above plus a finite check prevents propagating them.
        safe &= np.all(np.isfinite(small),axis=(1,2))
        bad = np.flatnonzero(~safe)
        if len(bad):
            ratio[bad] = self._full_ratios(roots[bad],target[bad])
        self.fallback_count += len(bad);self.ratio_count += len(roots)
        return HopUpdate(roots,target,ratio,jdelta,safe,e,delta,u,small)

    def accept(self,update,take):
        """Woodbury inverse update only for accepted local proposals.

        Periodic reconstruction and residual checks bound accumulated drift.
        Cache is rebuilt from the current theta at every draw/optimization step.
        """
        ids = np.flatnonzero(take)
        if not len(ids):return
        rebuild = []
        for b in ids:
            r = update.roots[b]
            order = np.argsort(update.target[b])
            self.occ[r] = update.target[b,order]
            self.accepted[r] += 1
            if not update.safe[b] or self.accepted[r] % 32 == 0:
                rebuild.append(r);continue
            try:
                inverse = self.inv[r]
                if self.pf:
                    u = update.u[b]
                    new_inv = inverse-inverse@u@np.linalg.solve(update.small[b],u.T@inverse)
                    e,d = update.e[b],update.d[b]
                    new_a = self.a[r]+e@d-d.T@e.T
                    new_a = .5*(new_a-new_a.T)
                    self.a[r] = new_a[order[:,None],order[None,:]]
                    self.inv[r] = new_inv[order[:,None],order[None,:]]
                    self.inv[r] = .5*(self.inv[r]-self.inv[r].T)
                else:
                    e,d = update.e[b],update.d[b]
                    new_inv = inverse-inverse@e@np.linalg.solve(update.small[b],d@inverse)
                    self.a[r] = (self.a[r]+e@d)[order]
                    self.inv[r] = new_inv[:,order]
                if not np.all(np.isfinite(self.inv[r])):
                    raise np.linalg.LinAlgError('Nonfinite inverse')
                if np.linalg.norm(self.a[r],np.inf)*np.linalg.norm(self.inv[r],np.inf) >= 1e10:
                    raise np.linalg.LinAlgError('Ill-conditioned updated inverse')
                if self.accepted[r] % 8 == 0:
                    residual = np.max(abs(self.a[r]@self.inv[r]-np.eye(len(order))))
                    if residual > 1e-8:
                        raise np.linalg.LinAlgError('Inverse drift')
                # Use the sorted matrix for an exact current log amplitude.
                # No large Pfaffian is needed: include the permutation sign.
                crossings = np.sum(order[:,None] > order[None,:],where=np.triu(np.ones((len(order),len(order)),bool),1))
                self.logs[r] += np.log(complex(update.ratio[b]))+1j*np.pi*(crossings % 2)
            except (np.linalg.LinAlgError,FloatingPointError,ValueError):
                rebuild.append(r)
        self.rebuild(np.asarray(rebuild,int))

    def replace(self,roots,occ):
        roots = np.asarray(roots,int)
        self.occ[roots] = occ
        self.rebuild(roots)
