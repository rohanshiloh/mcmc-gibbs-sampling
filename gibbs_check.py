"""gibbs_check.py — check Chapter Two's q against Python, through PyKX.

Run from the repo root (any time; it loads the q files itself):

    python3 gibbs_check.py

Three checks, each printed and appended to gibbsData.txt:
  1. Exact: Lab A1's Gibbs sampler, transcribed into NumPy, fed the same normals q drew,
     must give the same chain to rounding.
  2. The draws: q's gamma, beta and truncated-normal generators against SciPy's distributions
     (Kolmogorov–Smirnov). These are the only new randomness in the chapter.
  3. Closed forms: Lab A2's Gibbs posterior against the exact t and inverse-gamma marginals,
     and Lab C3's posterior of the change minute against the exact sum over τ.
Needs: pykx numpy scipy."""
import os, numpy as np, pykx as kx
from scipy import stats

kx.q('system"l models.q"; system"S 42"')
out = []
def say(s=""):
    print(s); out.append(s)

say("── gibbs_check.py: q against Python ──")

# 1 · exact: the same normals in, the same chain out
kx.q('Z:(5000;2)#.mc.nrm 10000; c:.bv.gibbsz[0.95;0 3f;Z]')
Z = kx.q('raze Z').np().reshape(-1, 2)
cq = kx.q('raze c').np().reshape(-1, 2)
def gibbs_numpy(r, th, Z):                    # the pseudo-code, as a loop
    sd, out_ = np.sqrt(1 - r * r), np.empty_like(Z)
    x, y = th
    for i, (z0, z1) in enumerate(Z):          # for i = 1 to N
        x = r * y + sd * z0                   #   x ~ p(x | y)
        y = r * x + sd * z1                   #   y ~ p(y | x), the new x
        out_[i] = x, y
    return out_
cn = gibbs_numpy(0.95, (0.0, 3.0), Z)
d = np.abs(cq - cn).max()
say(f"1 · exact, Lab A1 at rho 0.95, 5,000 sweeps: max |q − NumPy| = {d:.2e}  {'PASS' if d < 1e-9 else 'FAIL'}")

# 2 · the draws against SciPy
n = 100000
rows = []
for a in (0.3, 2.5, 40.0):
    x = kx.q(f'.gb.gam[{n};{a}]').np()
    rows.append((f"gamma({a})", stats.kstest(x, stats.gamma(a).cdf).pvalue))
x = kx.q(f'.gb.beta[{n};2;5]').np(); rows.append(("beta(2,5)", stats.kstest(x, stats.beta(2, 5).cdf).pvalue))
for m in (0.0, -3.0, -8.0):
    x = kx.q(f'.gb.tnl[{n}#{m};{n}#0f]').np()
    rows.append((f"N({m:g},1) cut at 0", stats.kstest(x, stats.truncnorm(-m, np.inf, loc=m).cdf).pvalue))
x = kx.q(f'.gb.tnu[{n}#1f;{n}#0f]').np(); rows.append(("N(1,1) cut above 0", stats.kstest(x, stats.truncnorm(-np.inf, -1, loc=1).cdf).pvalue))
xs = np.linspace(-4, 4, 81); e = np.abs(kx.q('.gb.ncdf', xs).np() - stats.norm.cdf(xs)).max()
for nm, p in rows:
    say(f"2 · {nm:<20} KS p = {p:.3f}  {'PASS' if p > 0.001 else 'FAIL'}")
say(f"2 · ncdf on [-4, 4]: max error {e:.1e}  {'PASS' if e < 1e-7 else 'FAIL'}")

# 3 · closed forms
kx.q('system"S 42"; r:.sim.norm[2500;0.0004;0.01]; ch:.gb.chain[.nm.step r;{x`mu`s2};`mu`s2!(0f;0.0004);20000;1000]; D:1000_ch`draws')
r = kx.q('r').np(); D = kx.q('raze D').np().reshape(-1, 2)
nn, ybar, s2 = len(r), r.mean(), r.var(ddof=1)
mu_t = stats.t(nn - 1, loc=ybar, scale=np.sqrt(s2 / nn))
s2_ig = stats.invgamma((nn - 1) / 2, scale=(nn - 1) * s2 / 2)
for nm, x, dist in (("A2 μ vs t", D[:, 0], mu_t), ("A2 σ² vs inverse gamma", D[:, 1], s2_ig)):
    p = stats.kstest(x, dist.cdf).pvalue
    say(f"3 · {nm:<22} mean {x.mean():.6g} vs {dist.mean():.6g}; KS p = {p:.3f}  {'PASS' if p > 0.001 else 'FAIL'}")
kx.q('system"S 42"; N:.sim.cp[390;231;35f;41f]; cp:.gb.chain[.cp.step[N;1f;0.02];{`float$x`l1`l2`tau};`l1`l2`tau!(30f;30f;195);10000;1000]')
tau = kx.q('`long$(1000_cp`draws)[;2]').np()
N = kx.q('N').np().astype(float); T = len(N); S = np.cumsum(N); k = np.arange(1, T)
from scipy.special import gammaln
lw = gammaln(1 + S[k - 1]) - (1 + S[k - 1]) * np.log(0.02 + k) + gammaln(1 + S[-1] - S[k - 1]) - (1 + S[-1] - S[k - 1]) * np.log(0.02 + T - k)
pe = np.exp(lw - lw.max()); pe /= pe.sum()
pg = np.bincount(tau - 1, minlength=T - 1)[: T - 1] / len(tau)
tv = 0.5 * np.abs(pg - pe).sum()
say(f"3 · C3 τ vs exact sum       total variation {tv:.3f}  {'PASS' if tv < 0.05 else 'FAIL'}")

with open("gibbsData.txt", "a") as f:
    f.write("\n" + "\n".join(out) + "\n")
say("appended to gibbsData.txt")
