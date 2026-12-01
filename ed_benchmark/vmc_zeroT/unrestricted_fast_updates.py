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
    select: np.ndarray
    valid: np.ndarray
    d: np.ndarray
    inv_u: np.ndarray | None
    small: np.ndarray
    parity: np.ndarray
    support: np.ndarray | None = None
    coefficients: np.ndarray | None = None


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
        # For density-backflow Pfaffians cache F R.T. A local hop changes
        # only a few rows of R, all supported on the old/new site neighbours.
        # Ratio-only measurements reuse this projection for every target.
        self.projected = (np.empty((n,prepared.trial.g.Ns,nf),complex)
                          if self.pf and prepared.has_backflow else None)
        self.filled = (np.zeros((n,prepared.trial.g.Ns),bool)
                       if self.projected is not None else None)
        # Logical occupied order -> fixed storage column. Updating this small
        # permutation avoids sorting/copying the whole Ns x Nf projection.
        self.column_order = (np.tile(np.arange(nf),(n,1)) if self.projected is not None else None)
        self.fallback_count = 0
        self.ratio_count = 0
        self.rebuild_count = 0
        self.rebuild(np.arange(n))

    def rebuild(self,roots):
        roots = np.asarray(roots,int)
        if not len(roots):return
        if self.projected is None:
            a = self.p.matrix_rows(self.occ[roots])
        else:
            if self.p.trial.kernel_backend=='numba':
                from unrestricted_compiled import kernels
                projected,a = kernels()[4](self.p.matrix,self.p.trial.btargets,self.p.bweights,self.p.nu,self.occ[roots])
            else:
                ids,coeff = self.p.sparse_rows(self.occ[roots])
                rf = np.einsum('bip,bipj->bij',coeff,self.p.matrix[ids],optimize=True)
                projected = -rf.swapaxes(1,2)  # F R.T = -(R F).T
                a = np.einsum('bip,bipj->bij',coeff,
                    projected[np.arange(len(roots))[:,None,None],ids],optimize=True)
                a = .5*(a-a.swapaxes(1,2))
            self.projected[roots] = projected
            self.column_order[roots] = np.arange(self.occ.shape[1])
            self.filled[roots] = False
            self.filled[roots[:,None],self.occ[roots]] = True
        self.a[roots] = a
        self.logs[roots] = self.p.matrix_logs(a)+self.p.jastrow(self.occ[roots])
        self.safe[roots] = False;self.inv[roots] = 0.
        def assign(ids,matrices,inverse):
            if self.pf:inverse = .5*(inverse-inverse.swapaxes(1,2))
            residual = np.max(abs(matrices@inverse-np.eye(a.shape[-1])),axis=(1,2))
            condition = abs(matrices).sum(axis=2).max(axis=1)*abs(inverse).sum(axis=2).max(axis=1)
            good = (np.isfinite(self.logs[ids].real) & np.all(np.isfinite(inverse),axis=(1,2))
                    & (residual<1e-8) & (condition<1e10))
            self.inv[ids[good]] = inverse[good];self.safe[ids[good]] = True
        try:
            assign(roots,a,np.linalg.inv(a))
        except np.linalg.LinAlgError:
            # One singular root must not disable the other chains in a batch.
            for k,r in enumerate(roots):
                try:assign(np.array([r]),a[k:k+1],np.linalg.inv(a[k:k+1]))
                except np.linalg.LinAlgError:pass
        self.rebuild_count += len(roots)

    def _full_ratios(self,roots,target):
        # target is deliberately unsorted; its permutation sign is the
        # physical hopping sign relative to the sorted ket/root.
        return np.exp(self.p.logpsi(target)-self.logs[roots])

    def _projected_delta(self,roots,src,dst,occ,source,select,valid):
        """Exact changed A rows from sparse dR and cached F R.T.

        dR=C E_S.T, with S the concatenated old/new-site neighbours (duplicate
        sites are allowed). All unchanged-particle rows change only at src/dst;
        the moved row gets its complete old/new backflow difference.
        """
        p = self.p
        batch,rank = select.shape
        width = p.trial.btargets.shape[1]
        oldids,newids = p.trial.btargets[src],p.trial.btargets[dst]
        support = np.concatenate([oldids,newids],axis=1)
        c = np.zeros((batch,rank,2*width),complex)
        sites = occ[np.arange(batch)[:,None],select]
        c[:,:,0] = -p.bmatrix[sites,src[:,None]]
        c[:,:,width] = p.bmatrix[sites,dst[:,None]]
        n = self.filled[roots]
        oldcoeff = p.bweights[src]*(n[np.arange(batch)[:,None],oldids]-p.nu)
        newn = (n[np.arange(batch)[:,None],newids].astype(float)
                -(newids==src[:,None])+(newids==dst[:,None]))
        newcoeff = p.bweights[dst]*(newn-p.nu)
        oldcoeff[:,0] += 1.;newcoeff[:,0] += 1.
        br,slot = np.nonzero(source[np.arange(batch)[:,None],select] & valid)
        c[br,slot,:width] = -oldcoeff[br]
        c[br,slot,width:] = newcoeff[br]
        c *= valid[:,:,None]
        projected = self.projected[roots[:,None,None],support[:,:,None],self.column_order[roots,None,:]]
        delta = c@projected
        quadratic = (c@p.matrix[support[:,:,None],support[:,None,:]])@c.swapaxes(1,2)
        selected = delta[np.arange(batch)[:,None,None],np.arange(rank)[None,:,None],select[:,None,:]]
        block = selected-selected.swapaxes(1,2)+quadratic
        br,i,j = np.nonzero(valid[:,:,None] & valid[:,None,:])
        delta[br,i,select[br,j]] = block[br,i,j]
        return delta,support,c

    def propose(self,roots,src,dst,need_update=True):
        roots,src,dst = (np.asarray(x,int) for x in (roots,src,dst))
        occ = self.occ[roots]
        if not len(roots):raise ValueError('Empty hop proposal batch')
        if self.projected is not None and self.p.trial.kernel_backend=='numba':
            from unrestricted_compiled import kernels
            target,select,valid,delta,support,coefficients,small,inv_u,ratio = kernels()[1](
                self.p.matrix,self.p.bmatrix,self.p.trial.btargets,self.p.bweights,self.p.nu,
                self.occ,self.inv,self.projected,self.column_order,self.filled,
                roots,src,dst,need_update)
            if not need_update:inv_u = None
        else:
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
            support,coefficients = None,None
            if self.projected is None:
                delta = self.p.matrix_rows(target,select)-self.a[roots[:,None],select]
                delta *= valid[:,:,None]
            else:
                delta,support,coefficients = self._projected_delta(roots,src,dst,occ,source,select,valid)
            if self.pf:
                # Delta A = E D - D.T E.T. On the selected-selected block D
                # must contain half the skew change, to avoid double counting.
                block = delta[np.arange(len(roots))[:,None,None],np.arange(rank)[None,:,None],select[:,None,:]].copy()
                b,i,j = np.nonzero(valid[:,:,None] & valid[:,None,:])
                delta[b,i,select[b,j]] = .25*(block[b,i,j]-block[b,j,i])
            inverse = self.inv[roots]
            inv_u = None
            if rank == 1:
                column = inverse[np.arange(len(roots))[:,None],np.arange(occ.shape[1])[None,:],select[:,0,None]]
                base_ratio = 1+np.einsum('bi,bi->b',delta[:,0,:],column)
                if self.pf:
                    small = np.zeros((len(roots),2,2),complex)
                    small[:,0,1] = -base_ratio;small[:,1,0] = base_ratio
                else:
                    small = base_ratio[:,None,None].copy()
                ratio = base_ratio.copy()
            elif self.pf:
                # E consists of selected coordinate columns. Gather A^-1 E
                # directly, and reuse D A^-1 instead of multiplying dense E/U.
                dinv = delta@inverse
                col = inverse[np.arange(len(roots))[:,None,None],np.arange(occ.shape[1])[None,:,None],select[:,None,:]]*valid[:,None,:]
                cross = dinv[np.arange(len(roots))[:,None,None],np.arange(rank)[None,:,None],select[:,None,:]]*valid[:,None,:]+np.eye(rank)
                selected_inv = inverse[np.arange(len(roots))[:,None,None],select[:,:,None],select[:,None,:]]
                selected_inv = selected_inv*valid[:,:,None]*valid[:,None,:]
                small = np.empty((len(roots),2*rank,2*rank),complex)
                small[:,:rank,:rank] = selected_inv
                small[:,rank:,:rank] = cross
                small[:,:rank,rank:] = -cross.swapaxes(1,2)
                small[:,rank:,rank:] = dinv@delta.swapaxes(1,2)
                small = .5*(small-small.swapaxes(1,2))
                denominator = (-1.)**(rank*(rank+1)//2)
                ratio = denominator*np.exp(self.logpf(small))
                if need_update:inv_u = np.concatenate([col,-dinv.swapaxes(1,2)],axis=2)
            else:
                col = inverse[np.arange(len(roots))[:,None,None],np.arange(occ.shape[1])[None,:,None],select[:,None,:]]*valid[:,None,:]
                small = np.eye(rank)+delta@col
                if need_update:inv_u = col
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
        parity = (((occ>np.minimum(src,dst)[:,None]) & (occ<np.maximum(src,dst)[:,None])).sum(axis=1)%2)
        return HopUpdate(roots,target,ratio,jdelta,safe,select,valid,delta,inv_u,small,parity,
                         support if need_update else None,coefficients if need_update else None)

    def accept(self,update,take):
        """Woodbury inverse update only for accepted local proposals.

        Periodic reconstruction and residual checks bound accumulated drift.
        Cache is rebuilt from the current theta at every draw/optimization step.
        """
        ids = np.flatnonzero(take)
        if not len(ids):return
        roots = update.roots[ids]
        order = np.argsort(update.target[ids],axis=1)
        self.occ[roots] = np.take_along_axis(update.target[ids],order,axis=1)
        if self.filled is not None:
            self.filled[roots] = False
            self.filled[roots[:,None],self.occ[roots]] = True
        self.accepted[roots] += 1
        usable = update.safe[ids] & (self.accepted[roots]%32 != 0)
        rebuild = list(roots[~usable])
        ids,roots,order = ids[usable],roots[usable],order[usable]
        if len(ids):
            try:
                nf = self.occ.shape[1]
                if self.projected is not None and self.p.trial.kernel_backend=='numba':
                    from unrestricted_compiled import kernels
                    kernels()[2](self.a,self.inv,self.projected,self.column_order,self.p.matrix,
                        roots,ids,order,update.select,update.valid,update.d,update.inv_u,
                        update.small,update.support,update.coefficients)
                else:
                    inverse = self.inv[roots]
                    select,d = update.select[ids],update.d[ids]
                    nf = inverse.shape[1]
                    b = np.arange(len(ids))
                    new_a = self.a[roots].copy()
                    br,slot = np.nonzero(update.valid[ids])
                    new_a[br,select[br,slot],:] += d[br,slot]
                    if self.pf:
                        if select.shape[1]==1:
                            left = inverse[b,:,select[:,0]]
                            right = (inverse@d[:,0,:,None])[:,:,0]
                            base = update.small[ids,1,0]
                            new_inv = inverse+(left[:,:,None]*right[:,None,:]-right[:,:,None]*left[:,None,:])/base[:,None,None]
                        else:
                            inv_u = update.inv_u[ids]
                            new_inv = inverse+inv_u@np.linalg.solve(update.small[ids],inv_u.swapaxes(1,2))
                        new_a[br,:,select[br,slot]] -= d[br,slot]
                        new_a = .5*(new_a-new_a.swapaxes(1,2))
                        self.a[roots] = new_a[b[:,None,None],order[:,:,None],order[:,None,:]]
                        self.inv[roots] = new_inv[b[:,None,None],order[:,:,None],order[:,None,:]]
                        self.inv[roots] = .5*(self.inv[roots]-self.inv[roots].swapaxes(1,2))
                        if self.projected is not None:
                            support,c = update.support[ids],update.coefficients[ids]
                            df = self.p.matrix[np.arange(self.p.trial.g.Ns)[None,:,None],support[:,None,:]]@c.swapaxes(1,2)
                            columns = self.column_order[roots[:,None],select]
                            self.projected[roots[br],:,columns[br,slot]] += df[br,:,slot]
                            self.column_order[roots] = np.take_along_axis(self.column_order[roots],order,axis=1)
                    else:
                        if select.shape[1]==1:
                            column = inverse[b,:,select[:,0]]
                            right = (d[:,0,None,:]@inverse)[:,0,:]
                            new_inv = inverse-column[:,:,None]*right[:,None,:]/update.small[ids,0,0,None,None]
                        else:
                            new_inv = inverse-update.inv_u[ids]@np.linalg.solve(update.small[ids],d@inverse)
                        self.a[roots] = np.take_along_axis(new_a,order[:,:,None],axis=1)
                        self.inv[roots] = np.take_along_axis(new_inv,order[:,None,:],axis=2)
                ai,ii = self.a[roots],self.inv[roots]
                condition = abs(ai).sum(axis=2).max(axis=1)*abs(ii).sum(axis=2).max(axis=1)
                good = np.all(np.isfinite(ii),axis=(1,2)) & (condition<1e10)
                check = np.flatnonzero(self.accepted[roots]%8==0)
                if len(check):
                    residual = np.max(abs(ai[check]@ii[check]-np.eye(nf)),axis=(1,2))
                    good[check] &= residual<=1e-8
                valid_ids,valid_roots = ids[good],roots[good]
                self.logs[valid_roots] += np.log(update.ratio[valid_ids].astype(complex))+1j*np.pi*update.parity[valid_ids]
                rebuild.extend(roots[~good])
            except (np.linalg.LinAlgError,FloatingPointError,ValueError):
                rebuild.extend(roots)
        self.rebuild(np.asarray(rebuild,int))

    def replace(self,roots,occ):
        roots = np.asarray(roots,int)
        self.occ[roots] = occ
        self.rebuild(roots)
