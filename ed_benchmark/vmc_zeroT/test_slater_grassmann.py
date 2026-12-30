"""Gauge-invariant norm, phase and SR tangent tests."""
import numpy as np
from fullpf_symmetry import projectors
from slater_projected import SlaterSampler,evaluate,image_logs
from fullpf_projected_sampler import coherent_logs
from fullpf_projected import sr_system
from unrestricted_ansatz import sr_direction
from slater_grassmann import positive_qr,GrassmannTangent
from test_slater_periodic_chart import chart_setup

def test_tangents():
    for shape in [(1,1),(2,1)]:
        t,c,tp,p,x=chart_setup(*shape,22*shape[0]*shape[1],'random_0000')
        for chart in (None,c):
            theta=c.lift(tp) if chart is None else tp.copy();lift=lambda u:u if chart is None else chart.lift(u)
            base=t if chart is None else chart
            normalized,scale=positive_qr(t,chart,theta);q=lift(normalized)
            for tr in (False,True):
                physical=projectors(t.g,'gamma' if tr else 'off','none',tr,.31 if tr else 0.)
                sec=physical if chart is None else chart.quotient(physical)
                # Positive QR preserves both coherent projections.
                logs0=coherent_logs(image_logs(t.prepare(lift(theta)),sec,x),sec)
                logs1=coherent_logs(image_logs(t.prepare(q),sec,x),sec)
                np.testing.assert_allclose(np.exp(logs1+scale-logs0),1.,rtol=1e-9,atol=1e-9)
                a,b,_=SlaterSampler(t,sec,45,4,5).draw(q,16,1,1)
                e,z,j=evaluate(t,q,sec,a,b,4.,True,chart=chart)
                tangent=GrassmannTangent(t,chart,normalized,tr)
                zz=tangent.compress(z)
                u=np.random.default_rng(3).normal(size=tangent.nparam)
                full=tangent.lift(u);np.testing.assert_allclose(np.linalg.norm(u),np.linalg.norm(full),rtol=1e-12)
                def tangent_value(z,j,u,n):
                    return z[:,:n]@(u[:n]+1j*u[n:2*n])+j@u[2*n:2*n+j.shape[1]]+z[:,n:]@(u[2*n+j.shape[1]:2*n+j.shape[1]+base.nb]+1j*u[2*n+j.shape[1]+base.nb:])
                np.testing.assert_allclose(tangent_value(z,j,full,base.norb),tangent_value(zz,j,u,tangent.norb),rtol=1e-9,atol=1e-9)
                w=np.ones(len(a))/len(a)
                design,g,f=sr_system(base,sec,w,e,z.copy(),j.copy())
                reduced,gg,ff=sr_system(tangent,sec,w,e,zz.copy(),j.copy())
                dd,_=sr_direction(design,g,.05,tol=1e-9,solver='auto',maxiter=200,dual_max_rows=2048,sample_force=f)
                dr,_=sr_direction(reduced,gg,.05,tol=1e-9,solver='auto',maxiter=200,dual_max_rows=2048,sample_force=ff)
                np.testing.assert_allclose(dd,tangent.lift(dr),rtol=1e-6,atol=1e-7)
                print(t.g.Ns,'bloch' if chart else 'full','TR',tr,'parameters',base.nparam,tangent.nparam,
                      'max SR direction diff',np.max(abs(dd-tangent.lift(dr))),flush=True)
if __name__=='__main__':test_tangents()
