# Conditional-removal PSD estimator (research prototype, not production)

This is an alternative estimator for the **same** frozen number-conserving
variational state, not a new ansatz, optimization method, or pairing parameter.
It supports coherent momentum/little-group/time-reversal projected PF
amplitudes (including image-wise intrinsic nodes). The existing production
measurement is unchanged.

## Exact pair estimator

Let \(\Phi(x)\) be the full projected Fock amplitude, with probability
\(p(x)=|\Phi(x)|^2/Z\). Let the pair basis contain globally unique oriented
unordered physical bonds \(e=(i,j)\), using \(B_e=c_jc_i\). The fermionic
removal sign in \(B_a|x\rangle=s_a(x)|X\rangle\) is retained.

For each sampled configuration \(x\), let \(m(x)\) count occupied basis
bonds. If \(m(x)=0\), assign **zero** to the pair-RDM contribution and keep
the draw in the sample denominator. Otherwise remove one uniformly selected
occupied bond \(a\) to produce \(X\), a configuration of \(N-2\) particles.
The induced (possibly subnormalized) distribution of \(X\) is
\[
q(X)=\frac{1}{Z}\sum_{b\perp X}\frac{|\Phi(X+b)|^2}{m(X+b)}.
\]
Its missing mass is exactly \(P(m(x)=0)\). Define the complex vector
\(w_b=s_b(X+b)\Phi(X+b)^*\), with zero entries for forbidden insertions.
Then
\[
\Gamma_{bc}=\langle B_b^\dagger B_c\rangle
=\frac{1}{Z}\sum_X w_b w_c^*.
\]
We need only relative amplitudes
\(z_b=s_a(x)w_b/\Phi(x)^*\). In particular \(z_a=1\).
The unbiased conditional estimator is
\[
\widehat\Gamma(X)=
\frac{z z^\dagger}{\sum_b |z_b|^2/m(X+b)}.
\]
Multiplying by \(q(X)\) cancels the denominator exactly. For all nonzero
frames, the trace is a weighted harmonic mean of allowed \(m(X+b)\):
\[
1\leq\operatorname{tr}\widehat\Gamma\leq m_{\max}.
\]
For \(m=0\) frames the estimator is identically zero. Thus exact near-node
configurations cannot make the normalized per-frame RDM arbitrarily large.
Finite-precision ratios are still numerically checked; nonfinite or
inconsistent ratios fail explicitly rather than silently biasing estimates.

Efficient update of the insertion multiplicity:
\(m(X+(k,l))=m(X)+d_X(k)+d_X(l)+1\), where \(d_X(k)\) is the number
of occupied neighboring endpoints connected to \(k\) in the chosen pair
basis. This formula requires unique physical unordered bonds, which are
validated before measurement.

## One-body density matrix and momentum blocks

Independently remove one uniformly selected occupied site. The same argument
with \(m=N\) gives
\[
\widehat\rho=N\,z z^\dagger/\sum_i|z_i|^2.
\]
Every frame is PSD with exact trace \(N\). Pair and one-body estimators share
the precomputed PF image inverse, but their removal random variables are
independent. Multiple independent removals can be averaged (including zero
frames) using the same image inverse; this does not change the expectation.

For the translationally averaged bond RDM, write the insertion-vector
components as \(u_{R,a}\). Compute \(U_{q,a}=N_c^{-1/2}\sum_R
e^{i q\cdot R}u_{R,a}\). Each momentum block is the mean of
\(U_q U_q^\dagger\), positive semidefinite at all finite sample sizes.
The inverse Fourier transform yields the original displacement blocks, and
one-body spatial RDM is retained for independent-chain Wick/vertex
measurement. The optional production-style direct density diagonals are
unbiased but their replacement does not preserve the strict per-sample
PSD proof; report PSD only before that replacement.

## Validation and comparison

- `test_fullpf_conditional_rdm.py`: exhaustive small Fock distributions,
  including nonzero probability of no occupied pair bond; analytic
  unconditional pair/rho agreement, projected physical signed/ordinary
  sectors, coherent complex/time-reversal ratios and sparse intrinsic nodes;
  exact Fourier and trace-bound tests.
- `test_fullpf_conditional_rdm_multi.py`: repeated removal kernels compared
  to single removal, with sparse signed real nodes and shared image inverse.
- `benchmark_pf_conditional_rdm.py`: identical frozen projected MC roots and
  logs for old local estimator and conditional estimator. Discovery chains
  choose a fixed momentum/mode using old estimator only; heldout chains
  compare that fixed mode, far correlations, Wick/vertex and n(k).
  Timing excludes signature compilation but includes actual sample generation
  in equal-SE comparisons. The reported cost is for **pair/rho measurement
  plus sampling**, not a complete optimization step, not joint LC+SC.

Use full chain-level errors, not pointwise sample standard deviations, and
account for selection of a peak in q-space. Finite-sample PSD is structural
and does not establish superconductivity; report long-range correlation and
fixed-density finite-size scaling separately. The conditional latent
removal may add variance; speed should be judged at equal uncertainty,
not merely by per-frame timing.

### Rao–Blackwell variance guarantee (specific baseline)

For a fixed normalized mode \(v\), sampling one uniformly occupied source
bond \(a\) gives an unbiased random-row local estimator
\(L(x,a)=m(x)\operatorname{Re}[v_a^*\sum_b v_b z_b^*]\).
Given the residual configuration \(X\), the probability of the sampled
source is
\(P(a\mid X)=|w_a|^2/[m(X+a)D(X)]\), with
\(D(X)=\sum_b|w_b|^2/m(X+b)\).
Consequently
\[
\mathbb E[L\mid X]=|v^\dagger w|^2/D(X)
=v^\dagger\widehat\Gamma(X)v.
\]
The PSD estimator is thus its exact Rao–Blackwellization and cannot increase
variance relative to the **single sampled row** estimator using the same
amplitude list. This does not guarantee lower variance than the production
multi-origin estimator with more rows. Furthermore
\(0\leq v^\dagger\widehat\Gamma v\leq m_{\max}\)
implies \(\operatorname{Var}(L_{PSD})\leq m_{\max}\mu-\mu^2\).
The relative uncertainty can still be large for a weak pairing mode.
