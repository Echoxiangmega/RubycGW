# December 31 afternoon conditional PSD paired measurements

Research prototype, not a change to default VMC optimization or pair order.

Both rows are actual frozen 144-site, Nf=44 projected PF states at V/t=4,
t1/t=-0.5, t2/t=+0.5 (see source checkpoint metadata), independent sample
pool per state, 512 roots, 32 chains, sweep124, thin2, two CPU threads.
The production old estimator uses two uniformly chosen distinct cell
origins per frame. Conditional estimator uses one independently chosen
occupied site and one occupied basis bond per frame. Identical projected
roots/logs are hashed. Discovery on the first 16 old chain means, fixed
momentum/mode on the remaining 16 chains (no peak reselection). CPU time
for sampling includes the original first-call setup; later high-stat
benchmark explicitly warms sampler. Measurement signatures warmed separately.

| seed/sector | old measurement CPU s | conditional CPU s | fixed lambda old | conditional | paired difference | equal-SE CPU speed incl sampler |
|---|---:|---:|---:|---:|---:|---:|
| lc_opposite signed (0,1/2), real TR, 96 images | 342.204 | 89.026 | .66842(.05888) | .58027(.02609) | -.08815(.06451) | 12.24x |
| ps_co_even Gamma lg_A1 complex, 48 images | 161.486 | 43.252 | .76896(.05787) | .70549(.03236) | -.06347(.06147) | 8.48x |

CPU measurement speedups 3.844x / 3.734x. Fixed-mode heldout means agree
within 1.37/1.03 paired standard errors; finite 16-chain variance estimates
are noisy. This is **not** a claim of a 12x/8x speedup for a complete VAP
iteration or a joint LC+pair measurement.

Far-range correlations and cross-chain Wick vertex are both consistent
with no discernible pairing signal:

| seed | old far | conditional far | old vertex far | conditional vertex far |
|---|---:|---:|---:|---:|
| LC | .001191(.001100) | -.000092(.000595) | .001224(.001246) | -.000122(.000573) |
| CO | .009052(.010676) | .000055(.000858) | .008858(.010483) | .000085(.000898) |

Momentum occupation sum 44 exactly; maximum per-k paired z 2.15/2.21
across 24 momenta. Before direct density diagonal replacement, minimum
pair eigenvalues -3.26e-16/-3.21e-16 (roundoff); rho minima
8.56e-5/2.63e-4. Pair trace paired differences are under 1 sigma.
The latter two weak signals do not establish zero thermodynamic order.
