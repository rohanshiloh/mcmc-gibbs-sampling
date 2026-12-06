/ gibbs.q — Markov chain Monte Carlo in q. Chapter Two: Gibbs sampling, and Metropolis-within-Gibbs.
/ Adds .gb beside Chapter One's .mc (mcmc.q, unchanged): exact draws from the families that
/ full conditionals come from, and one driver that runs any sweep.
/ Load: q gibbs.q        Then: \l models.q   for the labs' conditionals and data.

if[not `mc in key `; system"l mcmc.q"];

\d .gb

/ ---------- exact draws from the standard families -------------------------
/ gamma(a, 1), n draws: Marsaglia & Tsang (2000). Squeeze a normal through d(1+cz)³ and
/ keep it with probability exp(z²/2 + d − dv + d log v). Rejected slots are drawn again.
gam1:{[n;a] d:a-1%3; c:1%sqrt 9*d; x:n#0n;
  while[count w:where null x;
    m:count w; z:.mc.nrm m; v:1+c*z; v:v*v*v; u:1-m?1f;
    ok:(v>0)&(log u)<(.5*z*z)+d+(d*log v)-d*v;
    x[w where ok]:d*v where ok];
  x}
/ for a<1, draw gamma(a+1) and multiply by U^(1/a)
gam:{[n;a] $[a<1; gam1[n;a+1]*(1-n?1f) xexp 1%a; gam1[n;a]]}
/ one inverse-gamma(a, b) draw: b/G with G ~ gamma(a, 1). Mean b/(a-1).
ig:{[a;b] b%first gam[1;a]}
/ beta(a, b), n draws: G₁/(G₁+G₂)
beta:{[n;a;b] x:gam[n;a]; x%x+gam[n;b]}
/ one draw from N(m, L Lᵀ), L a Cholesky factor (.mc.chol)
mvn:{[m;L] m+L mmu .mc.nrm count m}

/ N(m, 1) truncated to (lo, ∞), m and lo vectors: Robert (1995).
/ Near the mean (a = lo − m ≤ 0.45), draw normals until one clears a. Further out, propose a + Exp(α)
/ with α = (a + √(a²+4))/2 and keep it with probability exp(−(z−α)²/2). Unfilled slots go round again.
tnl:{[m;lo] a:lo-m; x:(count a)#0n;
  while[count w:where null x;
    b:a w; k:count w; z:.mc.nrm k;
    al:.5*b+sqrt 4+b*b; e:b-(log 1-k?1f)%al; d:e-al;
    x[w]:?[(b<=.45)&z>b; z; ?[(b>.45)&(log 1-k?1f)<=neg .5*d*d; e; 0n]]];
  m+x}
/ N(m, 1) truncated to (−∞, hi): the mirror image
tnu:{[m;hi] neg tnl[neg m;neg hi]}

/ standard normal CDF, Abramowitz & Stegun 26.2.17 (|error| < 7.5e-8)
ncdf:{t:1%1+0.2316419*abs x; p:(exp neg .5*x*x)%sqrt 2*.mc.pi;
  w:p*t*0.319381530+t*-0.356563782+t*1.781477937+t*-1.821255978+t*1.330274429;
  ?[x<0;w;1-w]}

/ categorical draws, one per row of a matrix of log weights (unnormalised): rows → indices 0..K-1
catl:{[L] P:exp L-max each L; C:sums each P; sum each C<(last each C)*1-(count L)?1f}
cat1:{first catl enlist x}

/ ---------- the driver ------------------------------------------------------
/ n sweeps of step (state → state) from s0. Every sweep's parameters are kept (f maps a state to
/ a float vector); every k-th state is kept whole, latent variables and all. n must be a multiple of k.
/ Keeping every state would hold every latent path: 20,000 sweeps of 1,500 volatilities is 240 MB.
chain:{[step;f;s0;n;k]
  B:{[step;f;k;b] r:1_k step\b`s; `s`p!(last r;f each r)}[step;f;k]\[n div k;`s`p!(s0;())];
  `draws`states!(raze 1_B`p;1_B`s)}

/ ---------- diagnostics beyond Chapter One's ---------------------------------
/ ESS with the autocorrelation sum allowed to run to lag L (.mc.ess stops at 200, too soon for slow chains)
essL:{[L;x] n:count x; x:x-avg x; v:x wsum x;
  r:({[x;k](k _ x) wsum neg[k]_x}[x] each 1+til L&n-1)%v;
  n%1+2*sum ((r<=0)?1b)#r}
ess:essL 2000
/ the posterior summary with that ESS
summ:{[nm;D] C:flip D;
  ([] param:nm; mean:avg each C; sd:dev each C;
      q025:.mc.qt[.025] each C; q50:.mc.qt[.5] each C; q975:.mc.qt[.975] each C; ess:ess each C)}

\d .
