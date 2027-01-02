import numpy as np
from fullpf_sr import PfDesign,_mapped_columns,_design_array

def test_mapped_selected_columns_all_signs(tmp_path):
    rng=np.random.default_rng(42)
    z=_design_array(17,12,str(tmp_path));z[:]=rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
    j=rng.normal(size=(17,4));d=PfDesign(z,j,9)
    ids=np.r_[np.arange(d.shape[1]),7,13,22,0]
    a=np.arange(1,z.shape[1]+1)
    code=d._pack(a,-a,np.zeros(j.shape[1],int))[ids]
    out=_mapped_columns(z,j,code,ids-2*d.n)
    assert np.array_equal(out,d.columns(ids))
    assert np.array_equal(out,PfDesign(np.array(z),j,9).columns(ids))
def test_mapped_column_gate_actual_large_small_width(tmp_path):
    # 256 MiB (the production gate). Include repeated, real J and complex
    # F/eta columns while avoiding a second complete large array.
    n=4096;m=4096
    z=_design_array(m,n,str(tmp_path));z[:]=.25-.125j;z[0,0]=1+2j
    j=np.arange(m*4,dtype=float).reshape(m,4)
    d=PfDesign(z,j,n-2);ids=np.array([0,5,n-3,n-2,2*(n-2),2*(n-2)+2,2*(n-2)+4,2*(n-2)+7,0])
    a=np.arange(1,n+1);code=d._pack(a,-a,np.zeros(j.shape[1],int))[ids]
    ref=np.empty((m,len(ids)),complex)
    for c,k in enumerate(code):
        ref[:,c]=j[:,ids[c]-2*d.n] if k==0 else z[:,k-1] if k>0 else 1j*z[:,-k-1]
    assert np.array_equal(d.columns(ids),np.vstack((ref.real,ref.imag)))
