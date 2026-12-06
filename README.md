# MCMC Sampling with q/KDB+ · Chapter Two: Gibbs Sampling

Gibbs sampling in q, written to be read beside its pseudo-code. Chapter Two derives full
conditionals and draws from them exactly — normal, gamma, inverse gamma, beta, truncated normal,
categorical, a whole latent path by forward filtering, backward sampling — with one Metropolis step
where a conditional has no name. Then data augmentation, blocking and collapsing, run on returns,
stochastic volatility, Roll's spread, fill probability and a change in the trading rate.

**Read it:** <https://rohanshiloh.github.io/mcmc-gibbs-sampling/>

## Files

| File | What it is |
|---|---|
| `index.html` | The document: the slow introduction, the conditionals, pseudo-code ↔ q, the labs, the charts |
| `mcmc.q` | Chapter One's engine, `.mc`, unchanged: normals, Cholesky, the MH sweep, diagnostics |
| `gibbs.q` | `.gb`: the draws (`gam`, `ig`, `beta`, `mvn`, `tnl`, `tnu`, `catl`, `ncdf`), the driver (`chain`), a longer ESS |
| `models.q` | The labs' data (`.sim.*`) and sweeps: `.bv .nm .reg .tr .svm .ksc .roll .pb .cp .sl .mk .vf` |
| `dump.q` | Runs every lab on seed 42: `gibbsDump[]` writes `gibbsData.txt`, `chainDump[]` writes `bench/*.csv` |
| `gibbs_check.py` | The PyKX check: an exact match against NumPy on the same draws, the draws against SciPy, two posteriors against closed forms |
| `charts.py` | Draws the labs' *Measured* charts from `bench/*.csv` into `measured/*.svg` |
| `gibbsData.txt` | The reference log of one full run (KDB-X 5.0, seed 42) |

## Run it

```
cd ~/Code/mcmc-gibbs-sampling && printf 'gibbsDump[]\nchainDump[]\n\\\\\n' | q dump.q
cd ~/Code/mcmc-gibbs-sampling && python3 gibbs_check.py    # ends: every line PASS
cd ~/Code/mcmc-gibbs-sampling && python3 charts.py         # optional: redraw measured/
```

`gibbs_check.py` needs `pykx numpy scipy`; `charts.py` needs `numpy pandas`.

## The labs

| Lab | Question | Sampler |
|---|---|---|
| A1 | What does correlation cost a Gibbs sampler? | two coordinates, checked against ρ² |
| A2 | Mean and variance of returns, exactly | Gibbs, against the closed form and Chapter One's MH |
| A3 | Correlated factors: block or one at a time? | blocked vs single-site regression |
| B1 | A CAPM with fat tails, and which days it distrusts | augmentation; ν by Metropolis-within-Gibbs |
| B2 | Stochastic volatility, day by day | single-site, odd then even |
| B3 | Stochastic volatility, the whole path; tomorrow's VaR | Kim–Shephard–Chib, blocked and collapsed |
| C1 | Roll's spread, derived; how mixing depends on c ÷ σᵤ | Gibbs on signs, c, σᵤ² |
| C2 | Will a resting order fill? | probit by augmentation (Albert–Chib) |
| C3 | When did the trading rate change? | Poisson change point, against the exact posterior |
| D1 | Which algo is cheaper? Arrival slippage by algo | Student-t by augmentation, algos pooled |
| D2 | Markouts by symbol and horizon, shrunk | normal–normal hierarchy, every conditional exact |
| D3 | Fill probability by venue | probit with venue levels pooled; centred covariates |

## Companions

- [Chapter One: Metropolis–Hastings](https://rohanshiloh.github.io/mcmc-metropolis-hastings/)
- [Chapter Three: Gradients](https://rohanshiloh.github.io/mcmc-gradients/)
- [Anatomy of a Fill](https://rohanshiloh.github.io/exec-tca-stack/): the tick stack whose spread, fill and trade tables Labs C1–D3 read, and whose slippage, markouts and fill rates Labs D1–D3 put a band on
