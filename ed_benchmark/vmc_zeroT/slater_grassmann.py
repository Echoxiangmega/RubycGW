"""Optional exact occupied-orbital gauge tangent for Slater determinants.

An invertible occupied rotation Q->QM scales every configuration by det M,
including linear density backflow. Positive-determinant QR preserves the
coherent complex and TR-real projected state. At orthonormal Q, remove the
traceless occupied rotations and both constant-amplitude directions for a
complex state. For real TR keep the single global intrinsic phase direction
(and its null real scale coordinate), because phase changes Re(e^iφ Ψ).
"""
import numpy as np

def _shapes(t,chart):
    return [(t.g.Ns,t.nf)] if chart is None else [(72,n) for n in chart.counts if n]

def _layout(t,chart):
    base=t if chart is None else chart
    off=0;blocks=[]
    for rows,cols in _shapes(t,chart):
        size=rows*cols;blocks.append((slice(off,off+size),rows,cols));off+=size
    if off!=base.norb:raise ValueError('Inconsistent orbital chart layout')
    return base,blocks

def positive_qr(t,chart,theta):
    """Return physically identical normalized determinant and log positive scale.
    Ψ(theta) = exp(log_scale) Ψ(normalized) even after real TR.
    """
    base,blocks=_layout(t,chart)
    orb=theta[:base.norb]+1j*theta[base.norb:2*base.norb]
    new=orb.copy();log_scale=0.
    for sl,rows,cols in blocks:
        u,r=np.linalg.qr(orb[sl].reshape(rows,cols),mode='reduced')
        diag=np.diag(r);mag=abs(diag)
        if np.any(mag<1e-12*max(1.,np.max(mag))) or not np.isfinite(mag).all():
            raise FloatingPointError('Nearly rank-deficient occupied orbital block')
        new[sl]=(u*(diag/mag)[None,:]).ravel()
        log_scale+=float(np.log(mag).sum())
    out=np.asarray(theta).copy();out[:base.norb]=new.real;out[base.norb:2*base.norb]=new.imag
    return out,log_scale

class GrassmannTangent:
    """Isometric real tangent chart at normalized occupied columns."""
    def __init__(self,t,chart,theta,real):
        base,blocks=_layout(t,chart)
        self.base=base;self.nf=t.nf;self.real=bool(real);self.nj=base.nj;self.nb=base.nb
        self.full_norb=base.norb;self.full_nparam=base.nparam
        orb=theta[:base.norb]+1j*theta[base.norb:2*base.norb]
        self.blocks=[];off=0
        for sl,rows,cols in blocks:
            q=orb[sl].reshape(rows,cols)
            if not np.allclose(q.conj().T@q,np.eye(cols),rtol=0.,atol=1e-10):
                raise ValueError('Grassmann tangent requires positive-QR normalized orbitals')
            basis=np.linalg.qr(q,mode='complete')[0][:,cols:]
            n=(rows-cols)*cols
            self.blocks.append((sl,rows,cols,q,basis,slice(off,off+n)));off+=n
        self.phase_index=off if self.real else None
        self.norb=off+int(self.real);self.nparam=2*self.norb+self.nj+2*self.nb
    def compress(self,z,max_mib=None):
        m=len(z)
        if z.shape!=(m,self.full_norb+self.nb):raise ValueError('Unexpected full orbital tangent layout')
        target=16*m*(self.norb+self.nb)
        if max_mib is not None and z.nbytes+target>max_mib*2**20:
            raise MemoryError('Full and reduced tangent buffers exceed --max-mib')
        out=np.empty((m,self.norb+self.nb),complex)
        if self.real:out[:,self.phase_index]=0.
        for sl,rows,cols,q,basis,small in self.blocks:
            v=z[:,sl].reshape(m,rows,cols)
            if basis.shape[1]:out[:,small]=np.matmul(basis.T,v).reshape(m,-1)
            if self.real:out[:,self.phase_index]+=np.einsum('mij,ij->m',v,q)/np.sqrt(self.nf)
        out[:,self.norb:]=z[:,self.full_norb:]
        return out
    def lift(self,d):
        if len(d)!=self.nparam:raise ValueError('Unexpected reduced real parameter layout')
        small=d[:self.norb]+1j*d[self.norb:2*self.norb]
        full=np.empty(self.full_norb,complex)
        for sl,rows,cols,q,basis,smallsl in self.blocks:
            val=basis@small[smallsl].reshape(rows-cols,cols)
            if self.real:val+=small[self.phase_index]*q/np.sqrt(self.nf)
            full[sl]=val.ravel()
        return np.r_[full.real,full.imag,d[2*self.norb:]]
